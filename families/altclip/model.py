# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AltCLIP vision transformer and normalized visual projection.

Precision: fp16 (the default) runs the 24 encoder layers in float16 (the layer norms
take their statistics in float32); the patch convolution, the class and position
embeddings, the pre-layer norm, the class-row post-layer norm, the visual projection, the
L2 normalization and the engine I/O stay float32. fp32 runs every layer in float32 with
TF32 off. ``--quantization fp8`` routes the encoder projections through FP8 Q/DQ (see
quantization.py).
"""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g
from .quantization import make_quant_context

_WORK_TYPES = {"fp32": (np.float32, trt.float32), "fp16": (np.float16, trt.float16)}


def resolve(root):
    root = Path(root)
    model = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if model.get("model_type") != "altclip" or model.get("architectures") != ["AltCLIPModel"]:
        raise ValueError("altclip requires AltCLIPModel metadata")
    cfg = model["vision_config"]
    if (
        cfg.get("hidden_act") != "quick_gelu"
        or cfg.get("num_channels", 3) != 3
        or cfg.get("is_decoder", False)
    ):
        raise NotImplementedError("altclip supports bidirectional RGB vision with QuickGELU")
    for key in (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "intermediate_size",
        "image_size",
        "patch_size",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"altclip requires positive integer {key}")
    if cfg["hidden_size"] % cfg["num_attention_heads"] or cfg["image_size"] % cfg["patch_size"]:
        raise ValueError("altclip requires complete attention heads and image patches")
    projection = model["projection_dim"]
    if type(projection) is not int or projection < 1:
        raise ValueError("altclip visual projection dimension must be positive")
    if not math.isfinite(cfg["layer_norm_eps"]) or cfg["layer_norm_eps"] <= 0:
        raise ValueError("altclip layer norm epsilon must be positive and finite")
    size = cfg["image_size"]
    edge = processor.get("size", {}).get("shortest_edge", 0)
    if (
        processor.get("crop_size") != {"height": size, "width": size}
        or type(edge) is not int
        or edge < size
    ):
        raise NotImplementedError("altclip requires the checkpoint center crop")
    if (
        processor.get("resample", 3) != 3
        or not all(
            processor.get(key, True)
            for key in (
                "do_resize",
                "do_center_crop",
                "do_rescale",
                "do_normalize",
                "do_convert_rgb",
            )
        )
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
    ):
        raise NotImplementedError(
            "altclip requires bicubic RGB resize, center crop, and normalized 1/255 pixels"
        )
    mean, std = processor["image_mean"], processor["image_std"]
    if (
        len(mean) != 3
        or len(std) != 3
        or not all(math.isfinite(v) for v in [*mean, *std])
        or min(std) <= 0
    ):
        raise ValueError("altclip requires finite RGB means and positive deviations")
    return dict(cfg, projection_dim=projection), {
        "input_image_h": size,
        "input_image_w": size,
        "shortest_edge": edge,
        "image_mean": mean,
        "image_std": std,
        "resample": 3,
        "hidden_size": projection,
    }


def build_engine(weights, cfg, *, verbose=False, precision="fp16", quant_ctx=None):
    if precision not in _WORK_TYPES:
        raise NotImplementedError(f"altclip builds fp16 or fp32, not {precision}")
    work_np, work_trt = _WORK_TYPES[precision]
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    # TF32 would round every float32 product to a 10-bit mantissa; the fp32 build is the
    # checkpoint's own float32 network.
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    width, heads, size, patch = (
        cfg[k] for k in ("hidden_size", "num_attention_heads", "image_size", "patch_size")
    )
    grid, head_dim = size // patch, width // heads
    length = grid * grid + 1

    def norm(source, prefix):
        return g.add_layer_norm(
            network,
            source,
            weights[prefix + ".weight"],
            weights[prefix + ".bias"],
            cfg["layer_norm_eps"],
        )

    def linear(source, prefix, dtype=work_np):
        matmul = quant_ctx.matmul(prefix) if quant_ctx is not None else None
        return g.add_linear(
            network,
            source,
            weights[prefix + ".weight"],
            weights.get(prefix + ".bias"),
            dtype,
            matmul=matmul,
        )

    def cast(source, dtype):
        if source.dtype == dtype:
            return source
        return network.add_cast(source, dtype).get_output(0)

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def multiply(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    kernel = np.ascontiguousarray(weights["vision_model.embeddings.patch_embedding.weight"])
    if kernel.shape != (width, 3, patch, patch):
        raise ValueError("altclip patch weights disagree with checkpoint metadata")
    embedded = network.add_convolution_nd(
        pixels, width, (patch, patch), trt.Weights(kernel), trt.Weights()
    )
    embedded.stride_nd = (patch, patch)
    tokens = shuffle(embedded.get_output(0), (1, width, grid * grid), (0, 2, 1))
    cls = g.add_constant(network, (1, 1, width), weights["vision_model.embeddings.class_embedding"])
    combined = network.add_concatenation([cls, tokens])
    combined.axis = 1
    positions = weights["vision_model.embeddings.position_embedding.weight"]
    if positions.shape != (length, width):
        raise ValueError("altclip learned positions disagree with the image grid")
    hidden = g.add_sum(
        network, combined.get_output(0), g.add_constant(network, (1, length, width), positions)
    )
    hidden = cast(norm(hidden, "vision_model.pre_layrnorm"), work_trt)
    depth = {int(k.split(".")[3]) for k in weights if k.startswith("vision_model.encoder.layers.")}
    if depth != set(range(cfg["num_hidden_layers"])):
        raise ValueError("altclip encoder depth disagrees with checkpoint")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"vision_model.encoder.layers.{index}"
        source = norm(hidden, prefix + ".layer_norm1")
        q, k, v = [
            shuffle(
                linear(source, prefix + f".self_attn.{name}_proj"),
                (1, length, heads, head_dim),
                (0, 2, 1, 3),
            )
            for name in ("q", "k", "v")
        ]
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = multiply(
            scores, g.add_constant(network, (1, 1, 1, 1), np.asarray(head_dim**-0.5), work_np)
        )
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        context = shuffle(context, (1, heads, length, head_dim), (0, 2, 1, 3))
        hidden = g.add_sum(
            network,
            hidden,
            linear(shuffle(context, (1, length, width)), prefix + ".self_attn.out_proj"),
        )
        inner = linear(norm(hidden, prefix + ".layer_norm2"), prefix + ".mlp.fc1")
        scaled = multiply(inner, g.add_constant(network, (1, 1, 1), np.asarray(1.702), work_np))
        gate = network.add_activation(scaled, trt.ActivationType.SIGMOID).get_output(0)
        hidden = g.add_sum(network, hidden, linear(multiply(inner, gate), prefix + ".mlp.fc2"))
    cls = network.add_slice(hidden, (0, 0, 0), (1, 1, width), (1, 1, 1)).get_output(0)
    pooled = norm(cast(shuffle(cls, (1, width)), trt.float32), "vision_model.post_layernorm")
    projected = linear(pooled, "visual_projection", np.float32)
    if tuple(projected.shape) != (1, cfg["projection_dim"]):
        raise ValueError("altclip projection shape disagrees with checkpoint metadata")
    squared = multiply(projected, projected)
    magnitude = network.add_reduce(squared, trt.ReduceOperation.SUM, 1 << 1, True).get_output(0)
    magnitude = network.add_unary(magnitude, trt.UnaryOperation.SQRT).get_output(0)
    embedding = network.add_elementwise(
        projected, magnitude, trt.ElementWiseOperation.DIV
    ).get_output(0)
    embedding.name = "pooled_features"
    network.mark_output(embedding)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("altclip engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_embedding" or request.backend != "trt":
        raise ValueError("altclip supports image_to_embedding on TensorRT")
    precision = str(request.precision).lower()
    if precision not in _WORK_TYPES:
        raise NotImplementedError(f"altclip builds fp16 or fp32; got {request.precision}")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError(
            f"altclip supports quantization fp8 or none; got {request.quantization!r}"
        )
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("altclip supports one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("altclip does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("altclip does not support max_prefill_tokens")
    if request.fp32_layers or any(
        v is not None
        for v in (
            request.max_sequence_length,
            request.image_height,
            request.image_width,
            request.mtp_seq_len,
            request.video_num_frames,
        )
    ):
        raise NotImplementedError("altclip image embeddings use the checkpoint image resolution")
    cfg, runtime = resolve(request.model_dir)
    import torch

    tensors = torch.load(
        Path(request.model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    weights = {key: value.float().numpy() for key, value in tensors.items()}
    # fp8: the encoder projections are quantized from the original checkpoint while the graph
    # is built, with the stored activation scales. FP8 weights are never stored.
    quant_ctx = (
        make_quant_context(weights, cfg, "fp8", precision=precision)
        if request.quantization == "fp8"
        else None
    )
    writer.set_header(family="altclip", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(
            weights, cfg, verbose=request.verbose, precision=precision, quant_ctx=quant_ctx
        ),
    )
    writer.add_json("runtime.json", runtime)
    writer.add_json(
        "image_input_limits.json", {"max_decoded_pixels": 16_000_000, "max_decode_bytes": 512 << 20}
    )
