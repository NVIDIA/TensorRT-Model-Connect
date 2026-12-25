# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kandinsky ImageSR DiT FP8 quantization: which projections are FP8, their scales, the GEMM graph.

No FP8 or NVFP4 checkpoint of Kandinsky ImageSR 2.0 that TensorRT can use is published (the
upstream GGUF and ConvRot INT8 / W4A8 exports are ComfyUI formats), so the original BF16
checkpoint is quantized at build time. The layer list follows the upstream ConvRot recipe
(every linear of the 50 visual blocks), minus the attention output projection: TensorRT 11.5
cannot build an FP8 Quantize on the output of the fused attention. The patch embedding, the
final layer, the modulation and bias tables, the norms, the attention itself and the VAE stay
BF16.

FP8 W8A8 (``quantization="fp8"``): query, key, value and both feed-forward projections of
every block. Per-tensor e4m3 weights (``weight_scale = amax / 448``, computed at build time)
and a static per-tensor activation scale from ``fp8_activation_scales.json``. NVFP4 is not
offered: it lost more than twice the FP8 quality for no speed gain (see the README).

A projection whose packaged scale is ``null`` stays BF16.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
FORMATS = ("fp8",)
# A calibrated input above this multiple of the median of its kind keeps the projection BF16.
OUTLIER_FACTOR = 20.0
SCALES_PATH = Path(__file__).with_name("fp8_activation_scales.json")
# Projection stems inside ``visual_transformer_blocks.<i>``.
STEMS = (
    "self_attention.to_query",
    "self_attention.to_key",
    "self_attention.to_value",
    "feed_forward.in_layer",
    "feed_forward.out_layer",
)
_QUANTIZED_SUFFIXES = ("weight_scale", "weight_scale_2", "input_scale", "scale_weight")
_QUANTIZED_DTYPES = ("F8_E4M3", "F8_E5M2", "U8", "I8")


def projection_names(num_blocks: int) -> tuple[str, ...]:
    """Every quantized DiT projection (the FP8 recipe), in graph order."""
    return tuple(
        f"visual_transformer_blocks.{index}.{stem}" for index in range(num_blocks) for stem in STEMS
    )


def projection_kind(name: str) -> str:
    """The stem shared by one projection in every block (``feed_forward.in_layer``)."""
    prefix, index, stem = name.split(".", 2)
    if prefix != "visual_transformer_blocks" or not index.isdigit():
        raise ValueError(f"not a block projection: {name}")
    return stem


def model_key(cfg) -> str:
    """The model config the scales belong to."""
    return (
        f"kandinsky_imagesr-d{cfg.model_dim}-f{cfg.ff_dim}-b{cfg.num_visual_blocks}"
        f"-l{cfg.baked_latent_size}"
    )


def weight_sums(store) -> list[float]:
    """Absolute sums of the patch embedding and final projection: tell apart checkpoints of one model config."""
    return [
        float(np.abs(store.read_f32(name).astype(np.float64)).sum())
        for name in ("visual_embeddings.in_layer.weight", "out_layer.out_layer.weight")
    ]


def reject_quantized_checkpoint(store) -> None:
    """The build quantizes BF16 weights itself; an already quantized export is refused."""
    for name, (dtype, _shape) in sorted(store.headers.items()):
        if name.endswith(_QUANTIZED_SUFFIXES) or dtype in _QUANTIZED_DTYPES:
            raise ValueError(
                f"the kandinsky_imagesr transformer checkpoint is already quantized ({name}); "
                "--quantization fp8 needs the original BF16 checkpoint"
            )


def validated_scales(scales, num_blocks: int) -> dict[str, float | None]:
    """``{projection: input_scale or None}`` covering exactly the projections of the model."""
    if not isinstance(scales, dict):
        raise TypeError("kandinsky_imagesr activation scales must be a dictionary")
    expected = projection_names(num_blocks)
    missing = sorted(set(expected) - set(scales))
    unexpected = sorted(set(scales) - set(expected))
    if missing or unexpected:
        raise ValueError(
            "kandinsky_imagesr activation scales do not match the model: "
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
                f"kandinsky_imagesr activation scale for {name} must be positive and finite or null"
            )
        result[name] = float(value)
    return result


def load_scales(cfg, store, path: Path = SCALES_PATH) -> dict[str, float | None]:
    """The packaged FP8 activation scales for this checkpoint, or a clear error."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    key, sums = model_key(cfg), weight_sums(store)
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
            f"no kandinsky_imagesr activation scales for model {key} with weight sums {sums} "
            f"(the packaged scales are for {payload.get('model')} with weight sums {packaged}); "
            "run families/kandinsky_imagesr/calibrate_scales.py for this checkpoint"
        )
    return validated_scales(payload.get("scales"), cfg.num_visual_blocks)


def quantized_projections(quantization: str, cfg, store, scales: dict | None = None) -> dict:
    """``{projection: FP8 activation scale}`` for the DiT chunk graphs; null-scale ones stay BF16."""
    if quantization not in FORMATS:
        raise ValueError(
            f"kandinsky_imagesr quantization must be one of {FORMATS}, not {quantization!r}"
        )
    reject_quantized_checkpoint(store)
    if scales is None:
        scales = load_scales(cfg, store)
    else:
        scales = validated_scales(scales, cfg.num_visual_blocks)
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
    """``x @ weight.T + bias`` with FP8 operands; BF16 output as in ``Graph.linear``.

    ``x`` is ``[1, rows, in]`` BF16; ``weight`` is the ``[out, in]`` float32 checkpoint tensor and
    ``bias`` its ``[out]`` bias or None.
    """
    import tensorrt as trt

    if not math.isfinite(input_scale) or input_scale <= 0:
        raise ValueError("activation scale must be positive and finite")
    network = graph.net
    _, rows, in_features = x.shape
    out_features = int(weight.shape[0])
    if int(weight.shape[1]) != in_features:
        raise ValueError(f"linear input width {in_features} != weight {weight.shape[1]}")
    compute = x.dtype

    def scalar(value: float):
        data = np.asarray([value], dtype=np.float32)
        graph.keep_alive.append(data)
        return network.add_constant((1,), trt.Weights(data)).get_output(0)

    flat = graph.reshape(x, (rows, in_features))
    data, weight_scale = fp8_weight(weight)
    graph.keep_alive.append(data)
    scale = scalar(input_scale)
    quantized = network.add_quantize(flat, scale, trt.DataType.FP8).get_output(0)
    activation = network.add_dequantize(quantized, scale, compute).get_output(0)
    constant = network.add_constant(
        (out_features, in_features), trt.Weights(trt.DataType.FP8, data.ctypes.data, data.size)
    ).get_output(0)
    matrix = network.add_dequantize(constant, scalar(weight_scale), compute).get_output(0)
    product = network.add_matrix_multiply(
        activation, trt.MatrixOperation.NONE, matrix, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    product = graph.reshape(product, (1, rows, out_features))
    if bias is None:
        return product
    bias_tensor = graph.const(
        np.asarray(bias, dtype=np.float32).reshape(1, 1, out_features), compute
    )
    return network.add_elementwise(product, bias_tensor, trt.ElementWiseOperation.SUM).get_output(0)
