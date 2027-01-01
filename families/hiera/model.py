# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unmasked Hiera topology with mask-unit attention and max-pooled queries.

The encoder runs in the work precision: float16 (the default) or float32. The engine
input and the pooled features stay float32 at both precisions, and the layer-norm
statistics, the spatial mean and the pooler layer norm are float32 at both.
"""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g

# Encoder work type per build precision.
WORK_DTYPES = {"fp16": np.float16, "fp32": np.float32}


def unroll_indices(height, width, stages=3):
    values = np.arange(height * width, dtype=np.int32).reshape(1, height, width, 1)
    batch = 1
    for _ in range(stages):
        if height % 2 or width % 2:
            raise ValueError("hiera unrolling requires complete 2x2 units")
        height, width = height // 2, width // 2
        values = values.reshape(batch, height, 2, width, 2, 1).transpose(0, 2, 4, 1, 3, 5)
        batch *= 4
        values = values.reshape(batch, height, width, 1)
    return np.ascontiguousarray(values.reshape(-1))


def resolve(root):
    root = Path(root)
    cfg = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if cfg.get("model_type") != "hiera" or cfg.get("architectures") != ["HieraModel"]:
        raise ValueError("hiera requires an unmasked HieraModel backbone")
    if cfg.get("hidden_act", "gelu") != "gelu" or cfg.get("use_separate_position_embedding", False):
        raise NotImplementedError("hiera supports exact GELU and a joint spatial position table")
    if (
        cfg.get("query_stride") != [2, 2]
        or cfg.get("masked_unit_size") != [8, 8]
        or cfg.get("num_query_pool") != 3
    ):
        raise NotImplementedError("hiera supports three 2x2 query pools over 8x8 mask units")
    if (
        cfg.get("patch_size") != [7, 7]
        or cfg.get("patch_stride") != [4, 4]
        or cfg.get("patch_padding") != [3, 3]
        or cfg.get("num_channels", 3) != 3
    ):
        raise NotImplementedError("hiera supports the RGB stride-four overlapping patch stem")
    if (
        len(cfg["depths"]) != 4
        or len(cfg["num_heads"]) != 4
        or len(cfg["masked_unit_attention"]) != 4
    ):
        raise ValueError("hiera requires four attention stages")
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value < 1
        for value in [*cfg["depths"], *cfg["num_heads"]]
    ):
        raise ValueError("hiera stage depths and head counts must be positive integers")
    size = cfg["image_size"]
    if len(size) != 2 or size[0] != size[1] or size[0] < 32 or size[0] % 32:
        raise ValueError("hiera input must be square and cover complete mask units")
    final_width = int(cfg["embed_dim"] * cfg["embed_dim_multiplier"] ** 3)
    if cfg.get("hidden_size", final_width) != final_width:
        raise ValueError("hiera final hidden width disagrees with stage expansion")
    for stage, heads in enumerate(cfg["num_heads"]):
        if int(cfg["embed_dim"] * cfg["embed_dim_multiplier"] ** stage) % heads:
            raise ValueError("hiera stage width must be divisible by its head count")
    if not math.isfinite(cfg["layer_norm_eps"]) or cfg["layer_norm_eps"] <= 0:
        raise ValueError("hiera layer norm epsilon must be positive and finite")
    crop = processor.get("crop_size", {})
    edge = processor.get("size", {}).get("shortest_edge", 0)
    if crop != {"height": size[0], "width": size[1]} or edge < size[0]:
        raise NotImplementedError("hiera processor must center crop to the native model resolution")
    if (
        processor.get("resample", 3) != 3
        or not all(
            processor.get(key, True)
            for key in ("do_resize", "do_center_crop", "do_rescale", "do_normalize")
        )
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
    ):
        raise NotImplementedError(
            "hiera requires bicubic resize, center crop, and normalized 1/255 pixels"
        )
    mean, std = processor["image_mean"], processor["image_std"]
    if (
        len(mean) != 3
        or len(std) != 3
        or not all(math.isfinite(value) for value in [*mean, *std])
        or min(std) <= 0
    ):
        raise ValueError("hiera requires finite RGB means and positive deviations")
    return cfg, {
        "input_image_h": size[0],
        "input_image_w": size[1],
        "shortest_edge": edge,
        "image_mean": mean,
        "image_std": std,
        "resample": 3,
        "hidden_size": final_width,
    }


def build_engine(weights, cfg, *, dtype=np.float32, verbose=False):
    """Serialize the engine; ``dtype`` is the encoder work type (float32 or float16)."""
    dtype = np.dtype(dtype).type
    if dtype not in (np.float32, np.float16):
        raise ValueError(f"hiera builds float32 or float16, got {dtype}")
    work = trt.float16 if dtype == np.float16 else trt.float32
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)

    def linear(source, prefix):
        return g.add_linear(
            network, source, weights[prefix + ".weight"], weights[prefix + ".bias"], dtype=dtype
        )

    def cast(source, kind):
        if source.dtype == kind:
            return source
        return network.add_cast(source, kind).get_output(0)

    def norm(source, prefix):
        """Layer norm with float32 statistics; the output keeps the type of ``source``."""
        original = source.dtype
        source = cast(source, trt.float32)
        shape = (1,) * (len(source.shape) - 1) + (int(source.shape[-1]),)
        scale = g.add_constant(network, shape, weights[prefix + ".weight"])
        bias = g.add_constant(network, shape, weights[prefix + ".bias"])
        normalization = network.add_normalization_v2(
            source, scale, bias, 1 << (len(source.shape) - 1)
        )
        normalization.epsilon = cfg["layer_norm_eps"]
        return cast(normalization.get_output(0), original)

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def attention(source, prefix, heads, out_width, stride, window, masked):
        rows = int(source.shape[0])
        windows = rows // (stride * window) if masked else 1
        length = rows // windows
        head_dim = out_width // heads
        qkv = linear(source, prefix + ".qkv")
        qkv = shuffle(qkv, (1, length, windows, 3, heads, head_dim))
        projections = []
        for index in range(3):
            selected = network.add_slice(
                qkv,
                (0, 0, 0, index, 0, 0),
                (1, length, windows, 1, heads, head_dim),
                (1, 1, 1, 1, 1, 1),
            ).get_output(0)
            projections.append(
                shuffle(selected, (1, length, windows, heads, head_dim), (0, 3, 2, 1, 4))
            )
        query, key, value = projections
        if stride > 1:
            query = shuffle(query, (1, heads, windows, stride, length // stride, head_dim))
            query = network.add_reduce(query, trt.ReduceOperation.MAX, 1 << 3, False).get_output(0)
        scale = g.add_constant(network, (1, 1, 1, 1, 1), np.asarray(head_dim**-0.5), dtype)
        query = network.add_elementwise(query, scale, trt.ElementWiseOperation.PROD).get_output(0)
        scores = network.add_matrix_multiply(
            query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        probability = network.add_softmax(scores)
        probability.axes = 1 << 4
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, value, trt.MatrixOperation.NONE
        ).get_output(0)
        context = shuffle(context, (1, heads, windows, length // stride, head_dim), (0, 3, 2, 1, 4))
        return linear(shuffle(context, (rows // stride, out_width)), prefix + ".proj")

    size = cfg["image_size"][0]
    source = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    patch_weight = weights["embeddings.patch_embeddings.projection.weight"]
    patch_bias = weights["embeddings.patch_embeddings.projection.bias"]
    patch = network.add_convolution_nd(
        cast(source, work),
        cfg["embed_dim"],
        (7, 7),
        trt.Weights(np.ascontiguousarray(patch_weight, dtype=dtype)),
        trt.Weights(np.ascontiguousarray(patch_bias, dtype=dtype)),
    )
    patch.stride_nd, patch.padding_nd = (4, 4), (3, 3)
    grid = size // 4
    hidden = shuffle(patch.get_output(0), (cfg["embed_dim"], grid * grid), (1, 0))
    hidden = g.add_sum(
        network,
        hidden,
        g.add_constant(network, hidden.shape, weights["embeddings.position_embeddings"], dtype),
    )
    indices = unroll_indices(grid, grid)
    permutation = network.add_constant(indices.shape, indices).get_output(0)
    hidden = network.add_gather(hidden, permutation, 0).get_output(0)
    for stage, depth in enumerate(cfg["depths"]):
        width = int(cfg["embed_dim"] * cfg["embed_dim_multiplier"] ** stage)
        prefix = f"encoder.stages.{stage}.layers"
        observed = {int(name.split(".")[4]) for name in weights if name.startswith(prefix + ".")}
        if observed != set(range(depth)):
            raise ValueError("hiera stage depth disagrees with checkpoint")
        for index in range(depth):
            layer = f"{prefix}.{index}"
            stride = 4 if stage > 0 and index == 0 else 1
            normalized = norm(hidden, layer + ".layernorm_before")
            residual = hidden
            if int(hidden.shape[-1]) != width:
                projected = linear(normalized, layer + ".proj")
                grouped = shuffle(projected, (stride, int(projected.shape[0]) // stride, width))
                residual = network.add_reduce(
                    grouped, trt.ReduceOperation.MAX, 1 << 0, False
                ).get_output(0)
            masked = cfg["masked_unit_attention"][stage] or (
                index == 0 and cfg["masked_unit_attention"][max(stage - 1, 0)]
            )
            attended = attention(
                normalized,
                layer + ".attn",
                cfg["num_heads"][stage],
                width,
                stride,
                64 // 4**stage,
                masked,
            )
            hidden = g.add_sum(network, residual, attended)
            inner = linear(
                g.add_gelu(
                    network,
                    linear(norm(hidden, layer + ".layernorm_after"), layer + ".mlp.fc1"),
                    dtype,
                ),
                layer + ".mlp.fc2",
            )
            hidden = g.add_sum(network, hidden, inner)
    # The spatial mean and the pooler layer norm run in float32 at every precision.
    hidden = cast(hidden, trt.float32)
    pooled = network.add_reduce(hidden, trt.ReduceOperation.AVG, 1 << 0, True).get_output(0)
    pooled = norm(pooled, "pooler.layernorm")
    pooled.name = "pooled_features"
    network.mark_output(pooled)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("hiera engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_pooled_features" or request.backend != "trt":
        raise ValueError("hiera supports image_to_pooled_features on TensorRT")
    if request.precision not in WORK_DTYPES or request.quantization not in (None, "none"):
        raise NotImplementedError("hiera supports unquantized fp16 and fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("hiera supports one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("hiera does not support dynamic_kv_cache")
    if (
        request.fp32_layers
        or request.mtp_seq_len is not None
        or request.video_num_frames is not None
        or request.max_sequence_length is not None
    ):
        raise NotImplementedError("hiera does not support language or video build options")
    cfg, runtime = resolve(request.model_dir)
    if any(
        value is not None and value != cfg["image_size"][0]
        for value in (request.image_height, request.image_width)
    ):
        raise NotImplementedError("hiera uses the checkpoint processor resolution")
    from safetensors.numpy import load_file

    weights = load_file(str(Path(request.model_dir) / "model.safetensors"))
    writer.set_header(family="hiera", task=request.task, backend=request.backend)
    plan = build_engine(weights, cfg, dtype=WORK_DTYPES[request.precision], verbose=request.verbose)
    writer.add_bytes("model.plan", plan)
    writer.add_json("runtime.json", runtime)
