# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MMDiT FP8 quantization: which projections are FP8, their scales and the GEMM graphs.

No ModelOpt FP8 checkpoint of Stable Diffusion 3.5 Medium is published, so the
original BF16 checkpoint is quantized at build time. Only the MMDiT denoiser is quantized;
the CLIP and T5 text encoders and the VAE stay as they are.

FP8 W8A8 (``quantization="fp8"``): the projections of ``projection_names``, the two
feed-forward projections of the image stream (``ff.net.0.proj``, ``ff.net.2``) in every
block. Per-tensor e4m3 weights (``weight_scale = amax / 448``, computed at build time) and a
static per-tensor activation scale from ``data/sd3.5-medium-scales.json``.

Stay BF16: the attention projections of both streams and of the second image attention
and the text-stream feed-forward (quantizing them lost more image quality than they gained
in speed; NVFP4 on the image feed-forward lost more than twice the FP8 image quality and was
not faster, see the README), the attention output projections (TensorRT 11.5 can fail to
build a Quantize right after a fused attention), the patch, timestep, pooled-text and
context embedders, the adaLN modulation projections, the final projection, the norms and
the attention itself. A projection whose packaged scale is ``null`` also stays BF16.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
# A calibrated input above this multiple of the median of its kind keeps the projection BF16.
OUTLIER_FACTOR = 20.0
SCALES_PATH = Path(__file__).with_name("data") / "sd3.5-medium-scales.json"
# Calibrated image sizes; quantized builds accept sides in this range.
MIN_IMAGE_SIZE = 512
MAX_IMAGE_SIZE = 1024
# Tensors that only a quantized export carries.
_QUANTIZED_SUFFIXES = (
    "weight_scale",
    "weight_scale_2",
    "input_scale",
    "scale_weight",
    "scale_input",
)
_QUANTIZED_DTYPES = (np.dtype("uint8"), np.dtype("int8"))

# Projection stems inside a block: the feed-forward of the image stream, present in every block.
STEMS = ("ff.net.0.proj", "ff.net.2")


def projection_names(cfg: dict) -> tuple[str, ...]:
    """Every quantized MMDiT projection (the FP8 recipe), in graph order.

    ``cfg`` is the transformer section of ``config.resolve``.
    """
    return tuple(
        f"transformer_blocks.{index}.{stem}" for index in range(cfg["num_layers"]) for stem in STEMS
    )


def projection_kind(name: str) -> str:
    """The stem shared by one projection in every block (``ff.net.2``)."""
    prefix, index, stem = name.split(".", 2)
    if prefix != "transformer_blocks" or not index.isdigit():
        raise ValueError(f"not a block projection: {name}")
    return stem


def model_key(cfg: dict) -> str:
    """The model config the scales belong to."""
    return (
        f"sd3-l{cfg['num_layers']}-d{cfg['width']}-x{len(cfg['dual_attention_layers'])}"
        f"-q{cfg['qk_norm'] or 'none'}"
    )


def weight_sums(weights: dict) -> list[float]:
    """Absolute sums of the input and output projection weights: tell apart checkpoints of one model config."""
    return [
        float(np.abs(np.asarray(weights[name], dtype=np.float64)).sum())
        for name in ("pos_embed.proj.weight", "proj_out.weight")
    ]


def reject_quantized_checkpoint(weights: dict) -> None:
    """The build quantizes BF16 weights itself; an already quantized export is refused."""
    for name in sorted(weights):
        dtype = np.asarray(weights[name]).dtype
        if (
            name.endswith(_QUANTIZED_SUFFIXES)
            or dtype in _QUANTIZED_DTYPES
            or "float8" in dtype.name
        ):
            raise ValueError(
                f"the stable_diffusion_3 transformer checkpoint is already quantized ({name}); "
                "--quantization fp8 needs the original BF16 checkpoint"
            )


def validated_scales(scales, cfg: dict) -> dict[str, float | None]:
    """``{projection: input_scale or None}`` covering exactly the projections of ``cfg``."""
    if not isinstance(scales, dict):
        raise TypeError("stable_diffusion_3 activation scales must be a dictionary")
    expected = projection_names(cfg)
    missing = sorted(set(expected) - set(scales))
    unexpected = sorted(set(scales) - set(expected))
    if missing or unexpected:
        raise ValueError(
            f"stable_diffusion_3 activation scales do not match the model: "
            f"missing={missing[:4]}, unexpected={unexpected[:4]}"
        )
    result: dict[str, float | None] = {}
    for name in expected:
        value = scales[name]
        if value is None:
            result[name] = None
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(
                f"stable_diffusion_3 activation scale for {name} must be positive and finite or null"
            )
        result[name] = float(value)
    return result


def load_scales(cfg: dict, weights: dict, path: Path = SCALES_PATH) -> dict[str, float | None]:
    """The packaged FP8 activation scales for this checkpoint, or a clear error."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    key, sums = model_key(cfg), weight_sums(weights)
    packaged = payload.get("weight_abs_sums")
    same_weights = (
        isinstance(packaged, list)
        and len(packaged) == len(sums)
        and all(
            isinstance(value, (int, float)) and math.isclose(value, actual, rel_tol=1e-9)
            for value, actual in zip(packaged, sums)
        )
    )
    if payload.get("model") != key or not same_weights:
        raise ValueError(
            f"no stable_diffusion_3 activation scales for model {key} with weight sums {sums} (the "
            f"packaged scales are for {payload.get('model')} with weight sums {packaged}); run "
            "families/stable_diffusion_3/calibrate_scales.py for this checkpoint"
        )
    return validated_scales(payload.get("scales"), cfg)


def quantized_projections(
    quantization: str, cfg: dict, weights: dict, scales: dict | None = None
) -> dict:
    """``{projection: FP8 activation scale}`` for ``build_transformer_engine``."""
    if quantization != "fp8":
        raise ValueError(f"stable_diffusion_3 quantization must be fp8, not {quantization!r}")
    reject_quantized_checkpoint(weights)
    scales = load_scales(cfg, weights) if scales is None else validated_scales(scales, cfg)
    return {name: scale for name, scale in scales.items() if scale is not None}


def fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Per-tensor FP8 e4m3 ``[out, in]`` weight and its scale ``amax / 448``."""
    import ml_dtypes

    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.max(np.abs(values)))
    if not math.isfinite(amax) or amax <= 0:
        raise ValueError("FP8 weight must have a positive finite absolute maximum")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(values / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn)), scale


def quantized_linear(graph, x, weight, bias, input_scale: float):
    """``x @ weight.T + bias`` with FP8 operands, returned in FP32 as ``Graph.linear``.

    ``x`` is ``[batch, rows, in]`` (dynamic batch); ``weight`` is the ``[out, in]`` checkpoint
    tensor. The product runs in the work dtype on the 2-D ``[batch * rows, in]`` view.
    """
    import tensorrt as trt

    if not math.isfinite(input_scale) or input_scale <= 0:
        raise ValueError("activation scale must be positive and finite")
    network = graph.network
    _, rows, in_features = (int(v) for v in tuple(x.shape))
    out_features = int(weight.shape[0])
    if int(weight.shape[1]) != in_features:
        raise ValueError(f"linear input width {in_features} != weight {weight.shape[1]}")
    compute = graph.work
    flat = graph.reshape(graph.cast(x, compute), (-1, in_features))
    data, weight_scale = fp8_weight(weight)
    graph._arrays.append(data)
    scale = graph.constant(np.asarray([input_scale], dtype=np.float32), dtype=trt.float32)
    quantized = network.add_quantize(flat, scale, trt.DataType.FP8).get_output(0)
    activation = network.add_dequantize(quantized, scale, compute).get_output(0)
    constant = network.add_constant(
        (out_features, in_features), trt.Weights(trt.DataType.FP8, data.ctypes.data, data.size)
    ).get_output(0)
    w_scale = graph.constant(np.asarray([weight_scale], dtype=np.float32), dtype=trt.float32)
    matrix = network.add_dequantize(constant, w_scale, compute).get_output(0)
    product = network.add_matrix_multiply(
        activation, trt.MatrixOperation.NONE, matrix, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    product = graph.fp32(graph.reshape(product, (-1, rows, out_features)))
    if bias is None:
        return product
    return graph.add(
        product, graph.constant(np.asarray(bias).reshape(1, 1, out_features), dtype=trt.float32)
    )
