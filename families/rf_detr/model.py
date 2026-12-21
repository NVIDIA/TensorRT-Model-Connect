# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RF-DETR windowed DINOv2 backbone and its configured normalized spatial maps."""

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
    if model.get("model_type") != "rf_detr" or model.get("architectures") != [
        "RfDetrForObjectDetection"
    ]:
        raise ValueError("rf_detr requires RfDetrForObjectDetection checkpoint metadata")
    cfg = model["backbone_config"]
    if (
        cfg.get("model_type") != "rf_detr_dinov2"
        or cfg.get("hidden_act") != "gelu"
        or cfg.get("use_swiglu_ffn", False)
        or not cfg.get("apply_layernorm")
        or not cfg.get("reshape_hidden_states")
        or not cfg.get("qkv_bias")
        or cfg.get("num_channels") != 3
    ):
        raise NotImplementedError(
            "rf_detr supports the RGB exact-GELU DINOv2 backbone with normalized spatial outputs"
        )
    for key in (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "patch_size",
        "image_size",
        "num_windows",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"rf_detr requires a positive integer {key}")
    size = processor.get("size")
    if (
        size != dict(height=560, width=560)
        or cfg["patch_size"] != 14
        or cfg["num_windows"] != 4
        or cfg["hidden_size"] % cfg["num_attention_heads"]
    ):
        raise NotImplementedError("rf_detr supports the checkpoint's 560-pixel four-window grid")
    depth = cfg["num_hidden_layers"]
    taps = cfg.get("out_indices")
    if (
        not isinstance(taps, list)
        or len(taps) != 4
        or len(set(taps)) != 4
        or taps != sorted(taps)
        or any(type(t) is not int or not 1 <= t <= depth for t in taps)
    ):
        raise ValueError("rf_detr requires four ordered backbone output stages")
    windows = sorted(set(range(taps[-1] + 1)) - set(taps))
    if cfg.get("window_block_indexes") != windows:
        raise ValueError("rf_detr window blocks disagree with the reference config")
    if not math.isfinite(cfg.get("layer_norm_eps", 0)) or cfg.get("layer_norm_eps", 0) <= 0:
        raise ValueError("rf_detr normalization epsilon must be positive and finite")
    if (
        processor.get("resample") != 2
        or not all(
            processor.get(k, True) for k in ("do_resize", "do_rescale", "do_normalize", "do_pad")
        )
        or processor.get("image_mean") != [0.485, 0.456, 0.406]
        or processor.get("image_std") != [0.229, 0.224, 0.225]
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
    ):
        raise NotImplementedError("rf_detr requires the checkpoint ImageNet processor")
    return dict(cfg, input_size=560), dict(
        input_image_h=560,
        input_image_w=560,
        image_mean=processor["image_mean"],
        image_std=processor["image_std"],
        outputs=[
            dict(name=f"stage{index}", channels=cfg["hidden_size"], stride=cfg["patch_size"])
            for index in taps
        ],
    )


def build_engine(weights, cfg, *, verbose=False, precision="fp32", quant=None):
    """Serialize the backbone engine; ``precision`` is the work precision of the encoder.

    The input pixels and the four output maps stay float32 in every precision. ``quant``
    (a ``quantization.QuantContext``) routes its projections through FP8 Q/DQ.
    """
    import torch

    if precision not in ("fp16", "fp32"):
        raise NotImplementedError(f"rf_detr builds fp16 or fp32, got {precision!r}")
    work = np.float16 if precision == "fp16" else np.float32

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    width, heads, size, patch, windows = (
        cfg[k]
        for k in ("hidden_size", "num_attention_heads", "input_size", "patch_size", "num_windows")
    )
    grid, head_dim = size // patch, width // heads
    local = grid // windows
    batch = windows * windows
    length = 1 + local * local

    def constant(values):
        values = np.ascontiguousarray(values, dtype=work)
        return network.add_constant(values.shape, values).get_output(0)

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

    def linear(source, prefix):
        matmul = quant.matmul(prefix) if quant is not None else None
        return g.add_linear(
            network,
            source,
            weights[prefix + ".weight"],
            weights[prefix + ".bias"],
            dtype=work,
            matmul=matmul,
        )

    def norm(source, prefix):
        return g.add_layer_norm(
            network,
            source,
            weights[prefix + ".weight"],
            weights[prefix + ".bias"],
            cfg["layer_norm_eps"],
            dtype=work,
        )

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    embedded = g.add_conv2d(
        network,
        cast(pixels, trt.float16 if precision == "fp16" else trt.float32),
        weights["embeddings.patch_embeddings.projection.weight"],
        weights["embeddings.patch_embeddings.projection.bias"],
        stride=(patch, patch),
        dtype=work,
    )
    hidden = shuffle(embedded, (1, width, grid * grid), (0, 2, 1))
    position = weights["embeddings.position_embeddings"]
    native = math.isqrt(position.shape[1] - 1)
    if native * native != position.shape[1] - 1:
        raise ValueError("rf_detr learned positions do not form a square grid")
    patch_positions = (
        torch.from_numpy(position[:, 1:].copy())
        .reshape(1, native, native, width)
        .permute(0, 3, 1, 2)
    )
    patch_positions = torch.nn.functional.interpolate(
        patch_positions, size=(grid, grid), mode="bicubic", align_corners=False, antialias=True
    )
    patch_positions = patch_positions.permute(0, 2, 3, 1).reshape(1, grid * grid, width).numpy()
    hidden = g.add_sum(network, hidden, constant(patch_positions))
    hidden = shuffle(hidden, (1, windows, local, windows, local, width), (0, 1, 3, 2, 4, 5))
    hidden = shuffle(hidden, (batch, local * local, width))
    cls = np.repeat(weights["embeddings.cls_token"] + position[:, :1], batch, axis=0)
    joined = network.add_concatenation([constant(cls), hidden])
    joined.axis = 1
    hidden = joined.get_output(0)
    found = {int(k.split(".")[2]) for k in weights if k.startswith("encoder.layer.")}
    if found != set(range(cfg["num_hidden_layers"])):
        raise ValueError("rf_detr checkpoint depth disagrees with its metadata")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"encoder.layer.{index}"
        global_attention = index not in cfg["window_block_indexes"]
        attn_batch, attn_length = (1, batch * length) if global_attention else (batch, length)
        source = shuffle(hidden, (attn_batch, attn_length, width))
        source = norm(source, prefix + ".norm1")
        q, k, v = [
            shuffle(
                linear(source, prefix + f".attention.attention.{name}"),
                (attn_batch, attn_length, heads, head_dim),
                (0, 2, 1, 3),
            )
            for name in ("query", "key", "value")
        ]
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = multiply(scores, constant(np.full((1, 1, 1, 1), head_dim**-0.5)))
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        context = shuffle(context, (attn_batch, heads, attn_length, head_dim), (0, 2, 1, 3))
        projected = linear(
            shuffle(context, (attn_batch, attn_length, width)), prefix + ".attention.output.dense"
        )
        projected = shuffle(projected, (batch, length, width))
        scale = weights[prefix + ".layer_scale1.lambda1"].reshape(1, 1, width)
        hidden = g.add_sum(network, hidden, multiply(projected, constant(scale)))
        source = norm(hidden, prefix + ".norm2")
        source = linear(
            g.add_gelu(network, linear(source, prefix + ".mlp.fc1"), dtype=work),
            prefix + ".mlp.fc2",
        )
        scale = weights[prefix + ".layer_scale2.lambda1"].reshape(1, 1, width)
        hidden = g.add_sum(network, hidden, multiply(source, constant(scale)))
        if index + 1 in cfg["out_indices"]:
            tapped = norm(hidden, "layernorm")
            patches = network.add_slice(
                tapped, (0, 1, 0), (batch, local * local, width), (1, 1, 1)
            ).get_output(0)
            patches = shuffle(
                patches, (1, windows, windows, local, local, width), (0, 1, 3, 2, 4, 5)
            )
            output = cast(shuffle(patches, (1, grid, grid, width), (0, 3, 1, 2)), trt.float32)
            output.name = f"stage{index + 1}"
            network.mark_output(output)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("rf_detr engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_spatial_features" or request.backend != "trt":
        raise ValueError("rf_detr supports image_to_spatial_features on TensorRT")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if request.precision not in ("fp16", "fp32") or quantization not in (None, "fp8"):
        raise NotImplementedError("rf_detr supports fp16 or fp32, unquantized or fp8")
    if request.dynamic_kv_cache:
        raise NotImplementedError("rf_detr does not support dynamic_kv_cache")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("rf_detr supports one image on one GPU")
    if request.fp32_layers or any(
        v is not None
        for v in (request.max_sequence_length, request.mtp_seq_len, request.video_num_frames)
    ):
        raise NotImplementedError("rf_detr features have no language or video build options")
    cfg, runtime = resolve(request.model_dir)
    if any(
        v is not None and v != cfg["input_size"]
        for v in (request.image_height, request.image_width)
    ):
        raise NotImplementedError("rf_detr uses the checkpoint processor resolution")
    from safetensors.torch import load_file

    prefix = "backbone.0.encoder.encoder."
    tensors = load_file(str(Path(request.model_dir) / "model.safetensors"), device="cpu")
    weights = {
        name.removeprefix(prefix): tensor.float().numpy()
        for name, tensor in tensors.items()
        if name.startswith(prefix)
    }
    if not weights:
        raise ValueError("rf_detr checkpoint has no DINOv2 backbone weights")
    quant = None
    if quantization is not None:
        from .quantization import quant_context

        quant = quant_context(weights, cfg, quantization)
    writer.set_header(family="rf_detr", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(
            weights, cfg, verbose=request.verbose, precision=request.precision, quant=quant
        ),
    )
    writer.add_json("runtime.json", runtime)
