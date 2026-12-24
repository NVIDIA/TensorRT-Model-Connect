# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Funnel relative-shift attention, query pooling, and decoder upsampling.

Precision: fp16 (the default) runs the encoder and decoder layers in float16: projections,
the attention score terms, the attention-weighted sum, GELU-new and the residual stream.
The embedding table and its layer norm, the layer-norm statistics, the attention mask, the
softmax and the pooled mask stay float32. ``--precision fp32`` builds the float32 graph
(TF32 off). The engine reads int32 IDs and a float32 mask and writes float32 features at
both precisions. ``--quantization fp8`` (fp16 only) routes the layer projections through
FP8 Q/DQ (see quantization.py).
"""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    if cfg.get("model_type") != "funnel" or cfg.get("architectures") != ["FunnelModel"]:
        raise ValueError("funnel requires the encoder-and-decoder FunnelModel")
    if (
        cfg.get("attention_type") != "relative_shift"
        or cfg.get("pooling_type") != "mean"
        or not all(cfg.get(k, True) for k in ("pool_q_only", "separate_cls", "truncate_seq"))
        or cfg.get("hidden_act") != "gelu_new"
    ):
        raise NotImplementedError(
            "funnel supports relative shifts, query-only mean pooling, separate CLS, truncation, and GELU-new"
        )
    if len(cfg["block_sizes"]) != 3 or cfg["block_repeats"] != [1, 1, 1]:
        raise NotImplementedError("funnel supports three encoder blocks without layer repetition")
    for value in [
        *cfg["block_sizes"],
        *[
            cfg[k]
            for k in (
                "d_model",
                "n_head",
                "d_head",
                "d_inner",
                "num_decoder_layers",
                "vocab_size",
                "max_position_embeddings",
            )
        ],
    ]:
        if type(value) is not int or value < 1:
            raise ValueError("funnel dimensions and layer counts must be positive integers")
    if cfg["d_model"] % 2:
        raise ValueError("funnel sinusoidal embedding width must be even")
    if not math.isfinite(cfg["layer_norm_eps"]) or cfg["layer_norm_eps"] <= 0:
        raise ValueError("funnel layer norm epsilon must be positive and finite")
    maximum = 64 if max_sequence_length is None else max_sequence_length
    if (
        type(maximum) is not int
        or not 8 <= maximum <= cfg["max_position_embeddings"]
        or maximum % 4
    ):
        raise ValueError(
            "funnel padded sequence capacity must be a multiple of four between 8 and the checkpoint maximum"
        )
    padding = cfg.get("pad_token_id", 0)
    if type(padding) is not int or not 0 <= padding < cfg["vocab_size"]:
        raise ValueError("funnel padding ID must belong to its vocabulary")
    return dict(cfg, max_sequence_length=maximum, hidden_size=cfg["d_model"], pad_token_id=padding)


def pooling_indices(length):
    if length < 2 or length % 2:
        raise ValueError("funnel pooling requires an even sequence length")
    return np.asarray([0, *range(length - 1)], dtype=np.int32)


def upsampling_indices(length):
    # Truncation drops three trailing positions across the two encoder pools.
    return np.asarray([0, *np.repeat(np.arange(1, length // 4), 4), *([-1] * 3)], dtype=np.int32)


def relative_positions(length, width):
    inverse = np.float32(1) / np.power(
        np.float32(10000), np.arange(width // 2, dtype=np.float32) / (width // 2)
    )
    sequence = np.arange(-2 * length, 2 * length, dtype=np.float32)
    phase = sequence[:, None] * inverse[None]
    table = np.concatenate((np.sin(phase), np.cos(phase)), axis=1)
    positions = np.arange(length)
    result = []

    def selected(original, stride, pooled, shift):
        maximum = pooled[0] - original[0] + shift * len(pooled) * stride
        minimum = pooled[0] - original[-1]
        relative = np.arange(maximum, minimum - 1, -stride)
        return np.ascontiguousarray(table[relative + 2 * length])

    for block in range(3):
        pooled = positions if block == 0 else np.concatenate(([1 - 2**block], positions[1:-1:2]))
        cross = None if block == 0 else selected(positions, 2 ** (block - 1), pooled, 2)
        positions = pooled
        same = selected(positions, 2**block, positions, 1)
        result.append((same, cross))
    return result


_WORK_TYPES = {"fp32": (trt.float32, np.float32), "fp16": (trt.float16, np.float16)}
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def build_engine(weights, cfg, *, verbose=False, precision="fp32", quant=None):
    """Serialize the token-feature engine with the transformer layers in ``precision``.

    ``quant`` (a ``FunnelQuantContext``, fp16 only) routes its projections through FP8 Q/DQ.
    """
    if precision not in _WORK_TYPES:
        raise ValueError(f"funnel builds fp16 or fp32, not {precision!r}")
    if quant is not None and precision != "fp16":
        raise ValueError("funnel FP8 builds the fp16 graph only")
    work, work_np = _WORK_TYPES[precision]
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(settings, "all_build_routes", ""):
            # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
            settings.build_route = f"-{_DUAL_GEMM_KNOB}=off"
    capacity, width, heads, head_dim = (
        cfg[k] for k in ("max_sequence_length", "d_model", "n_head", "d_head")
    )
    relative = relative_positions(capacity, width)

    def constant(values, dtype=np.float32):
        values = np.ascontiguousarray(values, dtype=dtype)
        return network.add_constant(values.shape, values).get_output(0)

    def scalar(value, rank, dtype=np.float32):
        return constant(np.full((1,) * rank, value), dtype)

    def cast(source, dtype):
        if source.dtype == dtype:
            return source
        return network.add_cast(source, dtype).get_output(0)

    def operation(a, b, op):
        return network.add_elementwise(a, b, op).get_output(0)

    def add(a, b):
        return operation(a, b, trt.ElementWiseOperation.SUM)

    def multiply(a, b):
        return operation(a, b, trt.ElementWiseOperation.PROD)

    def linear(source, prefix):
        matmul = None
        if quant is not None and prefix in quant.projections:

            def matmul(net, activation):
                return quant.matmul(net, activation, prefix)

        return g.add_linear(
            network,
            source,
            weights[prefix + ".weight"],
            weights.get(prefix + ".bias"),
            work_np,
            matmul=matmul,
        )

    def norm(source, prefix):
        return g.add_layer_norm(
            network,
            source,
            weights[prefix + ".weight"],
            weights[prefix + ".bias"],
            cfg["layer_norm_eps"],
        )

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def pool(source, op):
        length = int(source.shape[1])
        selected = network.add_gather(
            source, constant(pooling_indices(length), np.int32), 1
        ).get_output(0)
        grouped = shuffle(selected, (1, length // 2, 2, *source.shape[2:]))
        return network.add_reduce(grouped, op, 1 << 2, False).get_output(0)

    def heads_layout(source):
        return shuffle(source, (1, int(source.shape[1]), heads, head_dim), (0, 2, 1, 3))

    def layer(query, key, mask, prefix, positions):
        qlen, klen = int(query.shape[1]), int(key.shape[1])
        q = multiply(
            heads_layout(linear(query, prefix + ".attention.q_head")),
            scalar(head_dim**-0.5, 4, work_np),
        )
        k = heads_layout(linear(key, prefix + ".attention.k_head"))
        v = heads_layout(linear(key, prefix + ".attention.v_head"))

        def biased(name):
            bias = weights[prefix + ".attention." + name] * np.float32(head_dim**-0.5)
            return add(q, constant(bias[None, :, None], work_np))

        content = network.add_matrix_multiply(
            biased("r_w_bias"), trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        relative_kernel = weights[prefix + ".attention.r_kernel"].reshape(width, heads * head_dim)
        # Positions and kernel are both constants: project them once in float32.
        projected = constant(np.matmul(positions, relative_kernel), work_np)
        projected = shuffle(projected, (len(positions), heads, head_dim), (1, 0, 2))
        projected = shuffle(projected, (1, heads, len(positions), head_dim))
        position_score = network.add_matrix_multiply(
            biased("r_r_bias"), trt.MatrixOperation.NONE, projected, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        shift = 1 if qlen == klen else 2
        reshaped = shuffle(position_score, (1, heads, len(positions), qlen))
        trimmed = network.add_slice(
            reshaped, (0, 0, shift, 0), (1, heads, len(positions) - shift, qlen), (1, 1, 1, 1)
        ).get_output(0)
        reshaped = shuffle(trimmed, (1, heads, qlen, len(positions) - shift))
        position_score = network.add_slice(
            reshaped, (0, 0, 0, 0), (1, heads, qlen, klen), (1, 1, 1, 1)
        ).get_output(0)
        same_segment = weights[prefix + ".attention.seg_embed"][1]
        segment = network.add_matrix_multiply(
            biased("r_s_bias"),
            trt.MatrixOperation.NONE,
            constant(same_segment[None, :, None], work_np),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        cls_mask = np.ones((1, 1, qlen, klen), np.float32)
        cls_mask[:, :, 0, :] = 0
        cls_mask[:, :, :, 0] = 0
        scores = add(content, multiply(position_score, constant(cls_mask, work_np)))
        scores = add(scores, multiply(segment, constant(cls_mask, work_np)))
        # The padding mask (a -1e6 offset) and the softmax run in float32.
        scores = cast(scores, trt.float32)
        blocked = operation(
            scalar(1, 4), shuffle(mask, (1, 1, 1, klen)), trt.ElementWiseOperation.SUB
        )
        scores = operation(scores, multiply(blocked, scalar(1e6, 4)), trt.ElementWiseOperation.SUB)
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        attended = network.add_matrix_multiply(
            cast(probability.get_output(0), work),
            trt.MatrixOperation.NONE,
            v,
            trt.MatrixOperation.NONE,
        ).get_output(0)
        attended = shuffle(attended, (1, heads, qlen, head_dim), (0, 2, 1, 3))
        attended = linear(
            shuffle(attended, (1, qlen, heads * head_dim)), prefix + ".attention.post_proj"
        )
        hidden = norm(add(query, attended), prefix + ".attention.layer_norm")
        inner = linear(hidden, prefix + ".ffn.linear_1")
        cubic = multiply(multiply(inner, inner), inner)
        argument = multiply(
            add(inner, multiply(cubic, scalar(0.044715, 3, work_np))),
            scalar(math.sqrt(2 / math.pi), 3, work_np),
        )
        activated = multiply(
            multiply(inner, scalar(0.5, 3, work_np)),
            add(
                scalar(1, 3, work_np),
                network.add_activation(argument, trt.ActivationType.TANH).get_output(0),
            ),
        )
        inner = linear(activated, prefix + ".ffn.linear_2")
        return norm(add(hidden, inner), prefix + ".ffn.layer_norm")

    ids = network.add_input("input_ids", trt.int32, (1, capacity))
    original_mask = network.add_input("attention_mask", trt.float32, (1, capacity))
    table = weights["embeddings.word_embeddings.weight"]
    if table.shape != (cfg["vocab_size"], width):
        raise ValueError("funnel embedding table disagrees with checkpoint metadata")
    hidden = network.add_gather(constant(table), ids, 0).get_output(0)
    # The embedding layer norm stays float32; the layers run in the work type.
    hidden = cast(norm(hidden, "embeddings.layer_norm"), work)
    mask = original_mask
    first_block = None
    for block, depth in enumerate(cfg["block_sizes"]):
        indices = {
            int(k.split(".")[3]) for k in weights if k.startswith(f"encoder.blocks.{block}.")
        }
        if indices != set(range(depth)):
            raise ValueError("funnel encoder depth disagrees with checkpoint")
        for index in range(depth):
            pooling = block > 0 and index == 0
            query = pool(hidden, trt.ReduceOperation.AVG) if pooling else hidden
            hidden = layer(
                query,
                hidden,
                mask,
                f"encoder.blocks.{block}.{index}",
                relative[block][int(pooling)],
            )
            if pooling:
                mask = pool(mask, trt.ReduceOperation.MIN)
        if block == 0:
            first_block = hidden
    zero = constant(np.zeros((1, 1, width)), work_np)
    extended = network.add_concatenation([hidden, zero])
    extended.axis = 1
    gather = upsampling_indices(capacity)
    gather[gather < 0] = int(hidden.shape[1])
    upsampled = network.add_gather(
        extended.get_output(0), constant(gather, np.int32), 1
    ).get_output(0)
    hidden = add(upsampled, first_block)
    for index in range(cfg["num_decoder_layers"]):
        hidden = layer(hidden, hidden, original_mask, f"decoder.layers.{index}", relative[0][0])
    hidden = cast(hidden, trt.float32)
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("funnel engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("funnel supports text_to_token_features on TensorRT")
    if request.precision not in _WORK_TYPES:
        raise NotImplementedError("funnel supports fp16 or fp32")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError(
            f"funnel supports quantization fp8 or none, got {request.quantization!r}"
        )
    if request.quantization == "fp8" and request.precision != "fp16":
        # FP8 inside the fp32 graph is slower than plain fp16, so FP8 uses the fp16 graph.
        raise NotImplementedError("funnel quantization=fp8 requires precision=fp16")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("funnel supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("funnel does not support dynamic_kv_cache")
    if request.fp32_layers or any(
        v is not None
        for v in (
            request.image_height,
            request.image_width,
            request.mtp_seq_len,
            request.video_num_frames,
        )
    ):
        raise NotImplementedError("funnel does not support image, video, or decoder-cache options")
    cfg = resolve(request.model_dir, request.max_sequence_length)
    if request.quantization == "fp8":
        from .quantization import check_not_quantized

        check_not_quantized(request.model_dir)
    import torch

    tensors = torch.load(
        Path(request.model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    weights = {key: value.float().numpy() for key, value in tensors.items()}
    writer.set_header(family="funnel", task=request.task, backend=request.backend)
    quant = None
    if request.quantization == "fp8":
        from .quantization import quantize

        quant = quantize(weights, cfg, "fp8")
    plan = build_engine(
        weights, cfg, verbose=request.verbose, precision=request.precision, quant=quant
    )
    writer.add_bytes("model.plan", plan)
    writer.add_json(
        "runtime.json",
        {k: cfg[k] for k in ("hidden_size", "vocab_size", "max_sequence_length", "pad_token_id")},
    )
