# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FLAVA vision transformer and normalized visual projection.

Precision: fp16 (the default) runs the 12 encoder blocks in float16: projections,
attention, GELU and the residual stream. The patch convolution, the class and position
embeddings, the layer-norm statistics, the final layer norm, the image projection and the
L2 normalization stay float32. ``--precision fp32`` builds the float32 graph (TF32 off).
The engine reads float32 pixels and writes float32 embeddings at both precisions.
``--quantization fp8`` (fp16 only) routes the encoder projections through FP8 Q/DQ
(see quantization.py).
"""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g


def resolve(root):
    root = Path(root)
    model = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if model.get("model_type") != "flava" or model.get("architectures") != ["FlavaForPreTraining"]:
        raise ValueError("flava requires FlavaForPreTraining metadata")
    cfg = model["image_config"]
    if (
        cfg.get("hidden_act") != "gelu"
        or cfg.get("num_channels", 3) != 3
        or cfg.get("is_decoder", False)
    ):
        raise NotImplementedError("flava supports bidirectional RGB vision with exact GELU")
    for key in (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "intermediate_size",
        "image_size",
        "patch_size",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"flava requires positive integer {key}")
    if cfg["hidden_size"] % cfg["num_attention_heads"] or cfg["image_size"] % cfg["patch_size"]:
        raise ValueError("flava requires complete attention heads and image patches")
    projection = model["projection_dim"]
    if type(projection) is not int or projection < 1:
        raise ValueError("flava visual projection dimension must be positive")
    if not math.isfinite(cfg["layer_norm_eps"]) or cfg["layer_norm_eps"] <= 0:
        raise ValueError("flava layer norm epsilon must be positive and finite")
    size = cfg["image_size"]
    resize = processor.get("size")
    if type(resize) is int:
        resize = {"height": resize, "width": resize}
    crop = processor.get("crop_size")
    if type(crop) is int:
        crop = {"height": crop, "width": crop}
    if resize != {"height": size, "width": size} or crop != {"height": size, "width": size}:
        raise NotImplementedError(
            "flava requires whole-image resize to its native square resolution"
        )
    edge = size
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
            "flava requires bicubic whole-image RGB resize and normalized 1/255 pixels"
        )
    mean, std = processor["image_mean"], processor["image_std"]
    if (
        len(mean) != 3
        or len(std) != 3
        or not all(math.isfinite(v) for v in [*mean, *std])
        or min(std) <= 0
    ):
        raise ValueError("flava requires finite RGB means and positive deviations")
    return dict(cfg, projection_dim=projection), {
        "input_image_h": size,
        "input_image_w": size,
        "shortest_edge": edge,
        "image_mean": mean,
        "image_std": std,
        "resample": 3,
        "hidden_size": projection,
    }


_WORK_TYPES = {"fp32": (trt.float32, np.float32), "fp16": (trt.float16, np.float16)}
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def build_engine(weights, cfg, *, verbose=False, precision="fp32", quant=None):
    """Serialize the image-embedding engine with encoder blocks in ``precision``.

    ``quant`` (a ``FlavaQuantContext``, fp16 only) routes its projections through FP8 Q/DQ.
    """
    if precision not in _WORK_TYPES:
        raise ValueError(f"flava builds fp16 or fp32, not {precision!r}")
    if quant is not None and precision != "fp16":
        raise ValueError("flava FP8 builds the fp16 graph only")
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
        matmul = None
        if quant is not None and prefix in quant.projections:

            def matmul(net, activation):
                return quant.matmul(net, activation, prefix)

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
    kernel = np.ascontiguousarray(
        weights["flava.image_model.embeddings.patch_embeddings.projection.weight"]
    )
    if kernel.shape != (width, 3, patch, patch):
        raise ValueError("flava patch weights disagree with checkpoint metadata")
    embedded = network.add_convolution_nd(
        pixels,
        width,
        (patch, patch),
        trt.Weights(kernel),
        trt.Weights(
            np.ascontiguousarray(
                weights["flava.image_model.embeddings.patch_embeddings.projection.bias"]
            )
        ),
    )
    embedded.stride_nd = (patch, patch)
    tokens = shuffle(embedded.get_output(0), (1, width, grid * grid), (0, 2, 1))
    cls = g.add_constant(network, (1, 1, width), weights["flava.image_model.embeddings.cls_token"])
    combined = network.add_concatenation([cls, tokens])
    combined.axis = 1
    positions = weights["flava.image_model.embeddings.position_embeddings"]
    if positions.shape != (1, length, width):
        raise ValueError("flava learned positions disagree with the image grid")
    hidden = g.add_sum(
        network, combined.get_output(0), g.add_constant(network, (1, length, width), positions)
    )
    # The embeddings stay float32; the encoder blocks run in the work type.
    hidden = cast(hidden, work)
    depth = {
        int(k.split(".")[4]) for k in weights if k.startswith("flava.image_model.encoder.layer.")
    }
    if depth != set(range(cfg["num_hidden_layers"])):
        raise ValueError("flava encoder depth disagrees with checkpoint")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"flava.image_model.encoder.layer.{index}"
        source = norm(hidden, prefix + ".layernorm_before")
        q, k, v = [
            shuffle(
                linear(source, prefix + f".attention.attention.{name}"),
                (1, length, heads, head_dim),
                (0, 2, 1, 3),
            )
            for name in ("query", "key", "value")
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
            linear(shuffle(context, (1, length, width)), prefix + ".attention.output.dense"),
        )
        inner = linear(norm(hidden, prefix + ".layernorm_after"), prefix + ".intermediate.dense")
        hidden = g.add_sum(
            network, hidden, linear(g.add_gelu(network, inner, work_np), prefix + ".output.dense")
        )
    # The class row, its layer norm, the projection and the L2 norm run in float32.
    hidden = cast(hidden, trt.float32)
    cls = network.add_slice(hidden, (0, 0, 0), (1, 1, width), (1, 1, 1)).get_output(0)
    pooled = norm(shuffle(cls, (1, width)), "flava.image_model.layernorm")
    projected = linear(pooled, "flava.image_projection", np.float32)
    if tuple(projected.shape) != (1, cfg["projection_dim"]):
        raise ValueError("flava projection shape disagrees with checkpoint metadata")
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
        raise RuntimeError("flava engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_embedding" or request.backend != "trt":
        raise ValueError("flava supports image_to_embedding on TensorRT")
    if request.precision not in _WORK_TYPES:
        raise NotImplementedError("flava supports fp16 or fp32")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError(
            f"flava supports quantization fp8 or none, got {request.quantization!r}"
        )
    if request.quantization == "fp8" and request.precision != "fp16":
        # FP8 inside the fp32 graph is slower than plain fp16, so FP8 uses the fp16 graph.
        raise NotImplementedError("flava quantization=fp8 requires precision=fp16")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("flava supports one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("flava does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("flava does not support max_prefill_tokens")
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
        raise NotImplementedError("flava image embeddings use the checkpoint image resolution")
    cfg, runtime = resolve(request.model_dir)
    if request.quantization == "fp8":
        from .quantization import check_not_quantized

        check_not_quantized(request.model_dir)
    import torch

    tensors = torch.load(
        Path(request.model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    weights = {key: value.float().numpy() for key, value in tensors.items()}
    writer.set_header(family="flava", task=request.task, backend=request.backend)
    quant = None
    if request.quantization == "fp8":
        from .quantization import quantize

        quant = quantize(weights, cfg, "fp8")
    plan = build_engine(
        weights, cfg, verbose=request.verbose, precision=request.precision, quant=quant
    )
    writer.add_bytes("model.plan", plan)
    writer.add_json("runtime.json", runtime)
