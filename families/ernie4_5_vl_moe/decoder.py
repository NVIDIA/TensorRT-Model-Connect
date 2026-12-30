# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One native BF16 TensorRT plan per decoder layer, with resident expert weights."""

import numpy as np
import tensorrt as trt

from .graph import write_plan


def _interleaved_rotary(graph, value, cosine, sine, dim):
    # ERNIE rotates adjacent lanes. Vision uses split-half rotation instead.
    indices = np.arange(dim, dtype=np.int32) ^ 1
    signs = np.tile(np.array([-1, 1], dtype=np.float32), dim // 2).reshape(1, 1, dim)
    wide = graph.cast(value, trt.float32)
    swapped = graph.mul(graph.gather(wide, graph.constant(indices), 2), graph.constant(signs))
    return graph.cast(graph.add(graph.mul(wide, cosine), graph.mul(swapped, sine)), value.dtype)


def _attention(graph, weights, config, prefix, hidden, slot, phases, capacity):
    net = graph.network
    heads, kv_heads, dim = config.heads, config.kv_heads, config.head_dim

    def project(name, count):
        matrix = weights[f"{prefix}.self_attn.{name}_proj.weight"]
        return graph.reshape(graph.linear(hidden, matrix), (count, 1, dim))

    phase_indices = graph.constant(np.repeat(np.arange(dim // 2, dtype=np.int32), 2))
    phase_lanes = graph.reshape(graph.gather(phases, phase_indices, 0), (1, 1, dim))
    cosine = graph.unary(phase_lanes, trt.UnaryOperation.COS)
    sine = graph.unary(phase_lanes, trt.UnaryOperation.SIN)
    query = _interleaved_rotary(graph, project("q", heads), cosine, sine, dim)
    key = _interleaved_rotary(graph, project("k", kv_heads), cosine, sine, dim)
    value = project("v", kv_heads)

    indices = graph.constant(np.arange(capacity, dtype=np.int32))
    future = graph.binary(indices, slot, trt.ElementWiseOperation.GREATER)
    mask = graph.reshape(future, (1, 1, 1, 1, capacity))
    updated = []
    for stem, row in (("k", key), ("v", value)):
        old = net.add_input(f"cache_{stem}", trt.bfloat16, (1, kv_heads, capacity, dim))
        update = net.add_kv_cache_update(
            old, graph.reshape(row, (1, kv_heads, 1, dim)), slot, trt.KVCacheMode.LINEAR
        )
        if update is None:
            raise RuntimeError("TensorRT rejected the ERNIE VL KV cache update")
        present = update.get_output(0)
        graph.output(present, f"present_{stem}")
        updated.append(graph.reshape(present, (1, kv_heads, 1, capacity, dim)))

    query = graph.reshape(query, (1, kv_heads, heads // kv_heads, 1, dim))
    scores = graph.attention_scores(query, updated[0], dim**-0.5)
    scores = graph.select(mask, graph.scalar(float("-inf"), 5), scores)
    probability = graph.cast(graph.softmax(scores, 4), trt.bfloat16)
    context = graph.projection(probability, updated[1], transpose_rhs=False)
    output = graph.reshape(graph.cast(context, trt.bfloat16), (1, config.width))
    return graph.linear(output, weights[f"{prefix}.self_attn.o_proj.weight"])


def _dense(graph, weights, prefix, value):
    gate = graph.linear(value, weights[f"{prefix}.gate_proj.weight"])
    up = graph.linear(value, weights[f"{prefix}.up_proj.weight"])
    return graph.swi_glu_down(gate, up, graph.constant(weights[f"{prefix}.down_proj.weight"]))


def _weighted_experts(graph, result, scores, expert_ids, top, width):
    scores = graph.reshape(graph.cast(scores, trt.bfloat16), (top, 1, 1))
    products = graph.mul(graph.cast(result, trt.bfloat16), scores)
    # Transformers updates the output by ascending expert ID, narrowing after each addition.
    indices = graph.reshape(graph.cast(expert_ids, trt.float32), (1, top))
    selected = graph.network.add_topk(indices, trt.TopKOperation.MIN, top, 2).get_output(1)
    order = graph.reshape(selected, (top,))
    products = graph.gather(products, order, 0)
    total = graph.slice(products, (0, 0, 0), (1, 1, width), (1, 1, 1))
    for index in range(1, top):
        contribution = graph.slice(products, (index, 0, 0), (1, 1, width), (1, 1, 1))
        total = graph.add(total, contribution)
    return graph.reshape(total, (1, width))


def _route(graph, weights, config, prefix, value, bank, layer, quant):
    net = graph.network
    top = config.top_k
    middle = config.expert_widths[bank]
    suffix = "weight" if bank == 0 else "weight_1"
    # Checkpoint router matrices are stored [hidden, experts], already in multiplication order.
    logits = graph.projection(
        value, graph.constant(weights[f"{prefix}.gate.{suffix}"]), transpose_rhs=False
    )
    probabilities = graph.softmax(logits, 1)
    correction = weights[f"{prefix}.moe_statics.e_score_correction_bias"][bank].reshape(1, -1)
    ranking = graph.add(probabilities, graph.constant(correction))
    selected = net.add_topk(ranking, trt.TopKOperation.MAX, top, 1 << 1).get_output(1)
    expert_ids = graph.reshape(selected, (top,))
    selected_probabilities = graph.gather(probabilities, expert_ids, 1)
    total = graph.reduce(selected_probabilities, trt.ReduceOperation.SUM, 1)
    total = graph.binary(total, graph.scalar(1e-12, 2), trt.ElementWiseOperation.MAX)
    scores = graph.binary(selected_probabilities, total, trt.ElementWiseOperation.DIV)

    packed = weights.expert_bank(
        f"{prefix}.experts",
        bank * config.experts_per_bank,
        config.experts_per_bank,
        config.width,
        middle,
    )
    batch = graph.reshape(value, (1, 1, config.width))
    experts = {"gate_up": None, "gate_up_bf16": packed.gate_up}
    experts.update({"down": None, "down_bf16": packed.down})
    if quant is not None and quant.quantizes(layer, bank):
        experts = quant.experts(layer, bank, packed)
    result = _selected_experts(graph, batch, expert_ids, experts, quant)
    return _weighted_experts(graph, result, scores, expert_ids, top, config.width)


def _selected(graph, stack, expert_ids):
    """The selected experts ``[top, out, in]`` of a constant stack, one dynamic slice each.

    The slices read only the selected experts. A Gather over the stack, then a transposed
    FP32 copy for the matmul, moved the expert weights several times per token.
    """
    net = graph.network
    zeros = graph.constant(np.zeros(2, dtype=np.int32))
    picks = []
    for index in range(expert_ids.shape[0]):
        expert = graph.slice(expert_ids, (index,), (1,), (1,))
        pick = net.add_slice(stack, (0, 0, 0), (1, *stack.shape[1:]), (1, 1, 1))
        pick.set_input(1, graph.concat([expert, zeros], 0))
        picks.append(pick.get_output(0))
    return graph.concat(picks, 0)


def _expert_weight(graph, quant, experts, name, expert_ids):
    """The selected experts of one projection in BF16: dequantized FP8 or the BF16 stack.

    TensorRT refuses a Gather on FP8 constants; a slice keeps the stored experts in FP8.
    """
    fp8 = experts[name]
    if fp8 is None:
        return _selected(graph, graph.constant(experts[f"{name}_bf16"]), expert_ids)
    net = graph.network
    picked = _selected(graph, quant.weight_grid(net, fp8), expert_ids)
    return quant.dequantize_weight(net, picked, fp8, trt.bfloat16)


def _expert_input(graph, quant, experts, name, value):
    """The matmul input: Quantize/Dequantize with the static scale of an FP8 projection."""
    fp8 = experts[name]
    return value if fp8 is None else quant.activation(graph.network, value, fp8.input_scale)


def _selected_experts(graph, batch, expert_ids, experts, quant):
    """The selected experts' SwiGLU MLPs: ``[top, 1, width]`` in BF16.

    The matmuls take BF16 operands and return BF16 (FP32 accumulation), as in Transformers;
    an FP8 projection (``quant``) runs as an FP8 GEMM. The SiLU and its product are evaluated
    in FP32 and rounded to BF16 like the reference.
    """
    net = graph.network
    top = expert_ids.shape[0]
    weight = _expert_weight(graph, quant, experts, "gate_up", expert_ids)
    projected = net.add_matrix_multiply(
        _expert_input(graph, quant, experts, "gate_up", batch),
        trt.MatrixOperation.NONE,
        weight,
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    middle = weight.shape[1] // 2
    gate = graph.cast(graph.slice(projected, (0, 0, 0), (top, 1, middle), (1, 1, 1)), trt.float32)
    up = graph.cast(
        graph.slice(projected, (0, 0, middle), (top, 1, middle), (1, 1, 1)), trt.float32
    )
    sigmoid = net.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
    silu = graph.cast(graph.cast(graph.mul(gate, sigmoid), trt.bfloat16), trt.float32)
    inner = graph.cast(graph.mul(silu, up), trt.bfloat16)
    return net.add_matrix_multiply(
        _expert_input(graph, quant, experts, "down", inner),
        trt.MatrixOperation.NONE,
        _expert_weight(graph, quant, experts, "down", expert_ids),
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)


def _moe(graph, weights, config, prefix, value, modality, layer, quant):
    is_text = graph.binary(
        modality, graph.constant(np.zeros((1, 1), dtype=np.int32)), trt.ElementWiseOperation.EQUAL
    )
    text = _route(graph, weights, config, prefix, value, 0, layer, quant)
    media = _route(graph, weights, config, prefix, value, 1, layer, quant)
    shared = _dense(graph, weights, prefix + ".shared_experts", value)
    return graph.add(graph.select(is_text, text, media), shared)


def _logits(graph, value, weights):
    projected = graph.projection(value, graph.constant(weights), transpose_rhs=True)
    return graph.round_or_keep(projected, value.dtype)


def write_decoder(writer, weights, config, capacity, *, verbose, quant=None):
    for layer in range(config.layers):
        prefix = f"model.layers.{layer}"

        def populate(graph, _builder, options):
            if quant is not None:
                # Keeps per-layer tactic names in the plan so the FP8 GEMMs can be inspected.
                options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
            net = graph.network
            hidden = net.add_input("hidden", trt.bfloat16, (1, config.width))
            slot = net.add_input("slot", trt.int32, (1,))
            phases = net.add_input("phases", trt.float32, (config.head_dim // 2,))
            normal = graph.rms_norm(
                hidden, weights[f"{prefix}.input_layernorm.weight"], config.norm_eps
            )
            hidden = graph.add(
                hidden, _attention(graph, weights, config, prefix, normal, slot, phases, capacity)
            )
            normal = graph.rms_norm(
                hidden, weights[f"{prefix}.post_attention_layernorm.weight"], config.norm_eps
            )
            if layer == 0:
                feed_forward = _dense(graph, weights, prefix + ".mlp", normal)
            else:
                modality = net.add_input("modality", trt.int32, (1, 1))
                feed_forward = _moe(
                    graph, weights, config, prefix + ".mlp", normal, modality, layer, quant
                )
            graph.output(graph.add(hidden, feed_forward), "next_hidden")

        write_plan(writer, f"layer_{layer}.plan", populate, verbose=verbose)

    def head(graph, _builder, _options):
        hidden = graph.network.add_input("hidden", trt.bfloat16, (1, config.width))
        normal = graph.rms_norm(hidden, weights["model.norm.weight"], config.norm_eps)
        logits = _logits(graph, normal, weights["lm_head.weight"])
        graph.output(logits, "logits")

    write_plan(writer, "lm_head.plan", head, verbose=verbose)
