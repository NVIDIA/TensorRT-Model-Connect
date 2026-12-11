# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plain TensorRT build entrypoint for timm SE-ResNet classifiers.

Depth comes from the checkpoint rather than a table: each stage's block count
is read from its `layer<n>.<index>` keys, and whether the block is a bottleneck
or a basic block is decided by whether a third convolution exists. The grouped
(SE-ResNeXt) case falls out of the 3x3's own weight shape.

This family only builds checkpoints that carry a squeeze-excitation gate; a
plain ResNet is a different family and is rejected rather than silently built
without its gate.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import tensorrt as trt

from . import graph
from .checkpoint import Checkpoint
from .quantization import calibrate_timm_seresnet, configure_fp8_build


if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


_BATCH_NORM_EPSILON = 1e-5
_STAGES = ("layer1", "layer2", "layer3", "layer4")


def _read_config(model_dir: Path) -> dict[str, Any]:
    path = model_dir / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"SEResNet model config is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("SEResNet config.json must contain one object")
    identity = value.get("model_type") or value.get("architecture")
    if identity is None:
        architectures = value.get("architectures")
        identity = architectures[0] if isinstance(architectures, list) and architectures else None
    if not isinstance(identity, str) or not identity.lower().startswith("seresnet"):
        raise ValueError(f"unsupported timm SE-ResNet model identity: {identity!r}")
    return value


def _preprocess_config(raw: dict[str, Any]) -> dict[str, Any]:
    nested = raw.get("pretrained_cfg")
    source = nested if isinstance(nested, dict) else raw
    input_size = source.get("input_size", [3, 224, 224])
    if isinstance(input_size, int):
        height = width = input_size
    elif (
        isinstance(input_size, list)
        and len(input_size) == 3
        and all(isinstance(value, int) and not isinstance(value, bool) for value in input_size)
        and input_size[0] == 3
    ):
        height, width = input_size[-2:]
    else:
        raise ValueError("SEResNet pretrained input_size must be [3, height, width]")
    mean = source.get("mean", [0.485, 0.456, 0.406])
    std = source.get("std", [0.229, 0.224, 0.225])
    if not isinstance(mean, list) or len(mean) != 3:
        raise ValueError("SEResNet image mean must contain three values")
    if not isinstance(std, list) or len(std) != 3:
        raise ValueError("SEResNet image std must contain three values")
    result = {
        "image_height": int(height),
        "image_width": int(width),
        "num_classes": int(raw.get("num_classes", source.get("num_classes", 1000))),
        "mean": [float(value) for value in mean],
        "std": [float(value) for value in std],
        "crop_pct": float(source.get("crop_pct", 0.95)),
        "interpolation": str(source.get("interpolation", "bicubic")),
    }
    if (
        result["image_height"] <= 0
        or result["image_width"] <= 0
        or result["num_classes"] <= 0
        or not 0.0 < result["crop_pct"] <= 1.0
        or any(value == 0.0 for value in result["std"])
        or result["interpolation"] not in {"bilinear", "bicubic"}
    ):
        raise ValueError("SEResNet preprocessing or classifier config is invalid")
    return result


def _layout(checkpoint: Checkpoint) -> dict[str, Any]:
    names = checkpoint.names
    depths: list[int] = []
    for stage in _STAGES:
        pattern = re.compile(rf"^{stage}\.(\d+)\.")
        indices = {int(match.group(1)) for match in map(pattern.match, names) if match}
        if not indices:
            raise ValueError(f"SEResNet checkpoint has no blocks for stage {stage}")
        if sorted(indices) != list(range(len(indices))):
            raise ValueError(f"SEResNet stage {stage} block indices are not contiguous")
        depths.append(len(indices))
    if not any(name.startswith("layer1.0.se.") for name in names):
        raise ValueError(
            "SEResNet checkpoint has no squeeze-excitation gate; a plain ResNet "
            "belongs to a different family"
        )
    # A third convolution is what separates a bottleneck from a basic block.
    return {"depths": depths, "bottleneck": "layer1.0.conv3.weight" in names}


def _fold_norm(
    checkpoint: Checkpoint, conv: str, norm: str, dtype: np.dtype
) -> tuple[np.ndarray, np.ndarray]:
    """Fold a batch norm into the convolution ahead of it."""
    weight = checkpoint.tensor(conv)
    gamma = checkpoint.tensor(f"{norm}.weight")
    beta = checkpoint.tensor(f"{norm}.bias")
    mean = checkpoint.tensor(f"{norm}.running_mean")
    variance = checkpoint.tensor(f"{norm}.running_var")
    if not (gamma.shape == beta.shape == mean.shape == variance.shape):
        raise ValueError(f"SEResNet norm {norm} has mismatched parameter shapes")
    if gamma.shape != (weight.shape[0],):
        raise ValueError(f"SEResNet norm {norm} does not match convolution {conv}")
    if np.any(variance + _BATCH_NORM_EPSILON <= 0.0):
        raise ValueError(f"SEResNet norm {norm} has a non-positive running variance")
    scale = gamma / np.sqrt(variance + _BATCH_NORM_EPSILON)
    return (weight * scale.reshape(-1, 1, 1, 1)).astype(dtype), (beta - mean * scale).astype(dtype)


def _weights(
    checkpoint: Checkpoint,
    layout: dict[str, Any],
    dtype: np.dtype,
) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    result["stem.weight"], result["stem.bias"] = _fold_norm(
        checkpoint, "conv1.weight", "bn1", dtype
    )
    convolutions = ("conv1", "conv2", "conv3") if layout["bottleneck"] else ("conv1", "conv2")
    for stage, depth in zip(_STAGES, layout["depths"]):
        for index in range(depth):
            prefix = f"{stage}.{index}"
            for position, leaf in enumerate(convolutions, start=1):
                weight, bias = _fold_norm(
                    checkpoint, f"{prefix}.{leaf}.weight", f"{prefix}.bn{position}", dtype
                )
                result[f"{prefix}.{leaf}.weight"] = weight
                result[f"{prefix}.{leaf}.bias"] = bias
            if f"{prefix}.downsample.0.weight" in checkpoint.names:
                weight, bias = _fold_norm(
                    checkpoint, f"{prefix}.downsample.0.weight", f"{prefix}.downsample.1", dtype
                )
                result[f"{prefix}.downsample.weight"] = weight
                result[f"{prefix}.downsample.bias"] = bias
            for leaf in ("fc1", "fc2"):
                result[f"{prefix}.se.{leaf}.weight"] = checkpoint.tensor(
                    f"{prefix}.se.{leaf}.weight"
                ).astype(dtype)
                result[f"{prefix}.se.{leaf}.bias"] = checkpoint.tensor(
                    f"{prefix}.se.{leaf}.bias"
                ).astype(dtype)
    result["fc.weight"] = checkpoint.tensor("fc.weight").astype(dtype)
    result["fc.bias"] = checkpoint.tensor("fc.bias").astype(dtype)
    if result["fc.weight"].ndim != 2 or result["fc.bias"].shape != (result["fc.weight"].shape[0],):
        raise ValueError("SEResNet classifier weights have incompatible shapes")
    return result


def _convolution(
    network,
    tensor,
    weights,
    key: str,
    module: str,
    dtype,
    *,
    stride: int = 1,
    padding: int = 0,
    groups: int = 1,
    quant=None,
    dequantized=None,
):
    """One BN-folded convolution; an FP8 convolution when ``quant`` quantizes ``module``.

    ``dequantized`` is an already quantized input to reuse (the block input).
    """
    if quant is not None and quant.should_quantize(module):
        if dequantized is None:
            dequantized = quant.quantize_input(network, tensor, module)
        return quant.convolution(
            network,
            dequantized,
            module,
            stride=(stride, stride),
            padding=(padding, padding),
            groups=groups,
        )
    return graph.convolution(
        network,
        tensor,
        weights[f"{key}.weight"],
        weights[f"{key}.bias"],
        stride=stride,
        padding=padding,
        groups=groups,
        dtype=dtype,
    )


def _block(
    network, tensor, weights, prefix: str, dtype, *, stride: int, bottleneck: bool, quant=None
):
    """One residual block whose output is gated before the residual add.

    timm puts the spatial stride on the 3x3 convolution and applies the gate
    after the last norm but before the add, so the shortcut is never gated.
    An FP8 block quantizes its input once for conv1 and the downsample (same
    input, same scale); the identity stays fp16, since the gate sits between
    the last convolution and the add, so a quantized identity fuses nothing.
    """
    identity = tensor
    first = f"{prefix}.conv1"
    shared = None
    if quant is not None and quant.should_quantize(first):
        shared = quant.quantize_input(network, tensor, first)
    if bottleneck:
        tensor = _convolution(
            network, tensor, weights, first, first, dtype, quant=quant, dequantized=shared
        )
        tensor = graph.relu(network, tensor)
        grouped = weights[f"{prefix}.conv2.weight"]
        # Grouped (SE-ResNeXt) convolutions store (out, in / groups, kh, kw).
        groups = max(1, int(weights[f"{prefix}.conv1.weight"].shape[0]) // int(grouped.shape[1]))
        tensor = _convolution(
            network,
            tensor,
            weights,
            f"{prefix}.conv2",
            f"{prefix}.conv2",
            dtype,
            stride=stride,
            padding=1,
            groups=groups,
            quant=quant,
        )
        tensor = graph.relu(network, tensor)
        tensor = _convolution(
            network, tensor, weights, f"{prefix}.conv3", f"{prefix}.conv3", dtype, quant=quant
        )
    else:
        tensor = _convolution(
            network,
            tensor,
            weights,
            first,
            first,
            dtype,
            stride=stride,
            padding=1,
            quant=quant,
            dequantized=shared,
        )
        tensor = graph.relu(network, tensor)
        tensor = _convolution(
            network,
            tensor,
            weights,
            f"{prefix}.conv2",
            f"{prefix}.conv2",
            dtype,
            padding=1,
            quant=quant,
        )
    tensor = graph.squeeze_excite(
        network, tensor,
        weights[f"{prefix}.se.fc1.weight"], weights[f"{prefix}.se.fc1.bias"],
        weights[f"{prefix}.se.fc2.weight"], weights[f"{prefix}.se.fc2.bias"],
        dtype=dtype,
    )
    if f"{prefix}.downsample.weight" in weights:
        down = f"{prefix}.downsample.0"
        reuse = (
            shared is not None
            and quant.should_quantize(down)
            and quant.input_scale(down) == quant.input_scale(first)
        )
        identity = _convolution(
            network,
            identity,
            weights,
            f"{prefix}.downsample",
            down,
            dtype,
            stride=stride,
            quant=quant,
            dequantized=shared if reuse else None,
        )
    return graph.relu(network, graph.add(network, tensor, identity))


def _build_engine(
    raw: dict[str, Any],
    checkpoint: Checkpoint,
    precision: str,
    verbose: bool,
    quantization: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    if precision == "fp16":
        numpy_dtype, tensor_dtype = np.float16, trt.float16
    elif precision == "fp32":
        numpy_dtype, tensor_dtype = np.float32, trt.float32
    else:
        raise ValueError(f"unsupported timm SEResNet precision: {precision}")
    config = _preprocess_config(raw)
    layout = _layout(checkpoint)
    weights = _weights(checkpoint, layout, numpy_dtype)
    if weights["fc.weight"].shape[0] != config["num_classes"]:
        raise ValueError("SEResNet classifier dimensions do not match config.json")
    quant_ctx = None
    if quantization == "fp8":
        if "quantization_config" in raw or any(
            name.endswith((".weight_scale", ".input_scale")) for name in checkpoint.names
        ):
            raise ValueError(
                "the checkpoint is already quantized; FP8 self-quantization needs the original"
            )
        quant_ctx = calibrate_timm_seresnet(
            layout,
            (config["image_height"], config["image_width"]),
            weights,
            quantization,
            precision=precision,
        )

    # The stem strides twice, then every stage after the first halves again.
    total_stride = 4 * 2 ** (len(_STAGES) - 1)
    height = config["image_height"]
    width = config["image_width"]
    if height % total_stride or width % total_stride:
        raise ValueError(f"SEResNet input {height}x{width} must be divisible by {total_stride}")
    if verbose:
        print(
            "[trtmc build] timm_seresnet: "
            f"image={height}x{width}, depths={layout['depths']}, "
            f"bottleneck={layout['bottleneck']}, classes={config['num_classes']}, "
            f"precision={precision}",
            file=sys.stderr,
        )

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    # Level 3 builds a faster engine than level 1, at the cost of a longer build.
    builder_config.builder_optimization_level = 3
    builder_config.avg_timing_iterations = 8
    builder_config.max_aux_streams = 0
    builder_config.set_flag(trt.BuilderFlag.DISABLE_TIMING_CACHE)
    builder_config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    configure_fp8_build(builder_config, quant_ctx)

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, height, width))
    if pixels is None:
        raise RuntimeError("TensorRT rejected the SEResNet input")
    hidden = pixels
    if hidden.dtype != tensor_dtype:
        cast = network.add_cast(hidden, tensor_dtype)
        if cast is None:
            raise RuntimeError("TensorRT rejected the SEResNet input cast")
        hidden = cast.get_output(0)

    stem = weights["stem.weight"]
    hidden = graph.convolution(
        network, hidden, stem, weights["stem.bias"],
        stride=2, padding=int(stem.shape[2]) // 2, dtype=numpy_dtype,
    )
    hidden = graph.relu(network, hidden)
    hidden = graph.max_pool(network, hidden, kernel=3, stride=2, padding=1)

    for position, (stage, depth) in enumerate(zip(_STAGES, layout["depths"])):
        for index in range(depth):
            hidden = _block(
                network, hidden, weights, f"{stage}.{index}", numpy_dtype,
                # Only the first block of stages after layer1 reduces.
                stride=2 if position > 0 and index == 0 else 1,
                bottleneck=bool(layout["bottleneck"]),
                quant=quant_ctx,
            )

    hidden = graph.global_average_pool(
        network, hidden, height // total_stride, width // total_stride
    )
    logits = graph.classifier(
        network, hidden, weights["fc.weight"], weights["fc.bias"], dtype=numpy_dtype
    )
    if logits.dtype != trt.float32:
        cast = network.add_cast(logits, trt.float32)
        if cast is None:
            raise RuntimeError("TensorRT rejected the SEResNet output cast")
        logits = cast.get_output(0)
    logits.name = "logits"
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError("TensorRT timm SEResNet engine build failed")
    return bytes(plan), config


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    """Build one timm SE-ResNet image-classification bundle."""
    if request.dynamic_kv_cache:
        raise NotImplementedError("timm_seresnet does not support dynamic_kv_cache")
    if request.image_height is not None:
        raise NotImplementedError("timm_seresnet does not support image_height")
    if request.image_width is not None:
        raise NotImplementedError("timm_seresnet does not support image_width")
    if request.video_num_frames is not None:
        raise NotImplementedError("timm_seresnet does not support video_num_frames")
    if request.max_batch_size != 1:
        raise NotImplementedError("timm_seresnet does not support max_batch_size")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("timm_seresnet does not support tensor parallelism")
    if request.context_parallel_size != 1:
        raise NotImplementedError("timm_seresnet does not support context parallelism")
    if request.task != "classification":
        raise ValueError("timm_seresnet supports only task=classification")
    if request.quantization not in {None, "none", "fp8"}:
        raise NotImplementedError(
            f"timm_seresnet supports quantization fp8 or none; got {request.quantization!r}"
        )
    if request.fp32_layers:
        raise NotImplementedError("timm_seresnet does not support mixed-precision layers")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("timm_seresnet does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("timm_seresnet does not support max_prefill_tokens")
    _positive_int(request.max_sequence_length or 1, "max_sequence_length")
    model_dir = Path(request.model_dir)
    raw = _read_config(model_dir)
    plan, runtime = _build_engine(
        raw,
        Checkpoint.open(model_dir),
        str(request.precision).lower(),
        bool(request.verbose),
        None if request.quantization in {None, "none"} else request.quantization,
    )
    writer.set_header(family="timm_seresnet", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_json(
        "runtime.json",
        {
            "input_image_h": runtime["image_height"],
            "input_image_w": runtime["image_width"],
            "crop_pct": runtime["crop_pct"],
            "interpolation": runtime["interpolation"],
            "image_mean": runtime["mean"],
            "image_std": runtime["std"],
        },
    )
