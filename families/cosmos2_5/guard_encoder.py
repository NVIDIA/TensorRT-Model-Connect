# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile the published Qwen3Guard checkpoint for native greedy classification."""

from pathlib import Path

from .denoiser import _Graph, _validate
from .prompt_encoder import prompt_rotary_tables


GUARD_CONTEXT = 1024
GUARD_VOCABULARY = 151936
_WIDTH = 1024
_LAYERS = 28
_QUERY_HEADS = 16
_KV_HEADS = 8
_HEAD_DIM = 128
_INTERMEDIATE = 3072


def guard_shapes() -> dict[str, tuple[int, ...]]:
    result = {
        "model.embed_tokens.weight": (GUARD_VOCABULARY, _WIDTH),
        "model.norm.weight": (_WIDTH,),
        "lm_head.weight": (GUARD_VOCABULARY, _WIDTH),
    }
    for index in range(_LAYERS):
        prefix = f"model.layers.{index}"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            result[f"{prefix}.{norm}.weight"] = (_WIDTH,)
        attention = f"{prefix}.self_attn"
        for name, heads in (("q", _QUERY_HEADS), ("k", _KV_HEADS), ("v", _KV_HEADS)):
            result[f"{attention}.{name}_proj.weight"] = (heads * _HEAD_DIM, _WIDTH)
        for name in ("q", "k"):
            result[f"{attention}.{name}_norm.weight"] = (_HEAD_DIM,)
        result[f"{attention}.o_proj.weight"] = (_WIDTH, _QUERY_HEADS * _HEAD_DIM)
        for name in ("gate", "up"):
            result[f"{prefix}.mlp.{name}_proj.weight"] = (_INTERMEDIATE, _WIDTH)
        result[f"{prefix}.mlp.down_proj.weight"] = (_WIDTH, _INTERMEDIATE)
    return result


def _attention(graph, hidden, weights, prefix, rotary):
    keys = f"{prefix}.self_attn"
    query, key, value = (
        graph.shape(
            graph.linear(hidden, weights, f"{keys}.{name}_proj"),
            (1, GUARD_CONTEXT, heads, _HEAD_DIM),
            (0, 2, 1, 3),
        )
        for name, heads in (("q", _QUERY_HEADS), ("k", _KV_HEADS), ("v", _KV_HEADS))
    )
    query = graph.normalize(query, weight=graph.weight(weights, f"{keys}.q_norm.weight"))
    key = graph.normalize(key, weight=graph.weight(weights, f"{keys}.k_norm.weight"))
    query, key = graph.apply_rope(query, rotary), graph.apply_rope(key, rotary)
    query = graph.compute(graph.binary("PROD", graph.fp32(query), graph.scalar(_HEAD_DIM**-0.5, 4)))
    layer = graph.network.add_attention(
        query, key, value, graph.trt.AttentionNormalizationOp.SOFTMAX, True
    )
    if layer is None:
        raise RuntimeError(f"TensorRT could not create Qwen3Guard attention for {prefix}")
    layer.decomposable = True
    output = graph.shape(
        layer.get_output(0), (1, _QUERY_HEADS, GUARD_CONTEXT, _HEAD_DIM), (0, 2, 1, 3)
    )
    rows = graph.shape(output, (GUARD_CONTEXT, _QUERY_HEADS * _HEAD_DIM))
    return graph.linear(rows, weights, f"{keys}.o_proj")


def _block(graph, rows, weights, prefix, rotary):
    hidden = graph.normalize(rows, weight=graph.weight(weights, f"{prefix}.input_layernorm.weight"))
    rows = graph.add(rows, _attention(graph, hidden, weights, prefix, rotary))
    hidden = graph.normalize(
        rows, weight=graph.weight(weights, f"{prefix}.post_attention_layernorm.weight")
    )
    gate = graph.silu(graph.linear(hidden, weights, f"{prefix}.mlp.gate_proj"))
    up = graph.linear(hidden, weights, f"{prefix}.mlp.up_proj")
    gated = graph.binary("PROD", graph.fp32(gate), graph.fp32(up))
    return graph.add(rows, graph.linear(gated, weights, f"{prefix}.mlp.down_proj"))


def build_guard_encoder(weights_path: Path, *, verbose: bool) -> bytes:
    import tensorrt as trt
    from safetensors import safe_open

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = _Graph(trt, network)
    inputs = network.add_input("input_ids", trt.int32, (GUARD_CONTEXT,))
    position = network.add_input("last_position", trt.int32, (1,))
    rotary = tuple(graph.constant(table) for table in prompt_rotary_tables(GUARD_CONTEXT))
    with safe_open(weights_path, framework="pt", device="cpu") as weights:
        _validate(guard_shapes(), weights)
        embedding = graph.constant(graph.weight(weights, "model.embed_tokens.weight"), bf16=True)
        rows = network.add_gather(embedding, inputs, axis=0).get_output(0)
        for index in range(_LAYERS):
            rows = _block(graph, rows, weights, f"model.layers.{index}", rotary)
        last = network.add_gather(rows, position, axis=0).get_output(0)
        last = graph.normalize(last, weight=graph.weight(weights, "model.norm.weight"))
        logits = graph.fp32(graph.linear(last, weights, "lm_head"))
        logits.name = "logits"
        network.mark_output(logits)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("TensorRT failed to build the Qwen3Guard checker")
        return bytes(plan)
