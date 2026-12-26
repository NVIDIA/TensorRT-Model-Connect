# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MOSS-Image DiT FP8 quantization: which projections are FP8, their scales and GEMM graphs.

No ModelOpt FP8 checkpoint of MOSS-Image-SFT is published, so the original BF16
checkpoint is quantized at build time. Only the 42 blocks of the MOSSImageTransformer are
quantized; the Qwen3.5 text encoder, the DiT text embedder and the VAE stay as they are.

FP8 W8A8 (``quantization="fp8"``): the two feed-forward projections of every DiT block
(``proj.ffn_up_gate`` and ``proj.ffn_down``, ``projection_names``). Per-tensor e4m3 weights
(``weight_scale = amax / 448``, computed at build time) and a static per-tensor activation
scale from ``data/moss-image-sft-scales.json``.

Stay BF16, for these measured reasons (B300, TensorRT 11.5, LPIPS of final images against the
BF16 bundle): the query, key and value projections give about 1.07x per DiT call alone and
raise the LPIPS from 0.11 (feed-forward only) to 0.17 together with the feed-forward
projections; the attention output projection, the text embedder, the time, modulation, input
and final projections, the norms and the attention itself. A projection whose packaged scale
is ``null`` also stays BF16. NVFP4 was measured and is not offered (README).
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
SCALES_PATH = Path(__file__).with_name("data") / "moss-image-sft-scales.json"
# Tensors that only a quantized export carries.
_QUANTIZED_SUFFIXES = (
    "weight_scale",
    "weight_scale_2",
    "input_scale",
    "scale_weight",
    "scale_input",
)

# Projection stems inside each DiT block (engine and checkpoint names are ``layers.<i>.<stem>``).
BLOCK_STEMS = ("proj.ffn_up_gate", "proj.ffn_down")


def projection_names(num_layers: int) -> tuple[str, ...]:
    """Every quantized DiT projection (the FP8 recipe), in graph order."""
    return tuple(f"layers.{index}.{stem}" for index in range(num_layers) for stem in BLOCK_STEMS)


def projection_kind(name: str) -> str:
    """The stem shared by one projection in every block (``proj.ffn_down``)."""
    prefix, index, stem = name.split(".", 2)
    if prefix != "layers" or not index.isdigit():
        raise ValueError(f"not a DiT block projection: {name}")
    return stem


def model_key(dim: int, num_layers: int, ffn_dim: int) -> str:
    """The model config the scales belong to."""
    return f"moss_image-h{int(dim)}-l{int(num_layers)}-i{int(ffn_dim)}"


def weight_sums(weights) -> list[float]:
    """Absolute sums of the input and output projection weights: tell apart checkpoints of one model config."""
    from .checkpoint import DIT_DIM, LATENT_CHANNELS

    return [
        float(np.abs(np.asarray(weights.get(name, shape), dtype=np.float64)).sum())
        for name, shape in (
            ("video_embedder.weight", (DIT_DIM, LATENT_CHANNELS)),
            ("final_linear_video.weight", (LATENT_CHANNELS, DIT_DIM)),
        )
    ]


def reject_quantized_checkpoint(weights) -> None:
    """The build quantizes BF16 weights itself; an already quantized export is refused."""
    for name in sorted(weights.files):
        if name.endswith(_QUANTIZED_SUFFIXES):
            raise ValueError(
                f"the MOSS-Image transformer checkpoint is already quantized ({name}); "
                "--quantization fp8 needs the original BF16 checkpoint"
            )


def validated_scales(scales, num_layers: int) -> dict[str, float | None]:
    """``{projection: input_scale or None}`` covering exactly the projections of the model."""
    if not isinstance(scales, dict):
        raise TypeError("MOSS-Image activation scales must be a dictionary")
    expected = projection_names(num_layers)
    missing = sorted(set(expected) - set(scales))
    unexpected = sorted(set(scales) - set(expected))
    if missing or unexpected:
        raise ValueError(
            f"MOSS-Image activation scales do not match the model: missing={missing[:4]}, "
            f"unexpected={unexpected[:4]}"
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
                f"MOSS-Image activation scale for {name} must be positive and finite or null"
            )
        result[name] = float(value)
    return result


def load_scales(weights, path: Path = SCALES_PATH) -> dict[str, float | None]:
    """The packaged FP8 activation scales for this checkpoint, or a clear error."""
    from .checkpoint import DIT_DIM, DIT_FFN_DIM, DIT_NUM_LAYERS

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    key, sums = model_key(DIT_DIM, DIT_NUM_LAYERS, DIT_FFN_DIM), weight_sums(weights)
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
            f"no MOSS-Image activation scales for model {key} with weight sums {sums} (the packaged "
            f"scales are for {payload.get('model')} with weight sums {packaged}); run "
            "families/moss_image/calibrate_scales.py for this checkpoint"
        )
    return validated_scales(payload.get("scales"), DIT_NUM_LAYERS)


def quantized_projections(quantization: str, weights, scales: dict | None = None) -> dict:
    """``{projection: (format, FP8 activation scale)}`` for the transformer graph."""
    from .checkpoint import DIT_NUM_LAYERS

    if quantization not in FORMATS:
        raise ValueError(f"MOSS-Image quantization must be one of {FORMATS}, not {quantization!r}")
    reject_quantized_checkpoint(weights)
    scales = load_scales(weights) if scales is None else validated_scales(scales, DIT_NUM_LAYERS)
    result = {}
    for name, scale in scales.items():
        if scale is None:
            continue
        result[name] = ("fp8", scale)
    return result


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


def quantized_linear(graph, x, weight, fmt: str, input_scale: float):
    """``x @ weight.T`` with FP8 operands and a BF16 result, as ``Graph.linear`` without bias.

    ``x`` is ``[1, rows, in]`` BF16 with dynamic ``rows``; ``weight`` is the ``[out, in]``
    checkpoint tensor.
    """
    import tensorrt as trt

    if fmt not in FORMATS:
        raise ValueError(f"unknown quantization format {fmt!r}")
    if not math.isfinite(input_scale) or input_scale <= 0:
        raise ValueError("activation scale must be positive and finite")
    network = graph.network
    in_features = int(x.shape[-1])
    out_features = int(weight.shape[0])
    if int(weight.shape[1]) != in_features:
        raise ValueError(f"linear input width {in_features} != weight {weight.shape[1]}")
    compute = x.dtype
    flat = graph.reshape(x, (-1, in_features))
    data, weight_scale = fp8_weight(weight)
    graph._owners.append(data)
    scale = graph.constant(np.asarray([input_scale], dtype=np.float32), trt.float32)
    quantized = network.add_quantize(flat, scale, trt.DataType.FP8).get_output(0)
    activation = network.add_dequantize(quantized, scale, compute).get_output(0)
    constant = network.add_constant(
        (out_features, in_features), trt.Weights(trt.DataType.FP8, data.ctypes.data, data.size)
    ).get_output(0)
    w_scale = graph.constant(np.asarray([weight_scale], dtype=np.float32), trt.float32)
    matrix = network.add_dequantize(constant, w_scale, compute).get_output(0)
    product = network.add_matrix_multiply(
        activation, trt.MatrixOperation.NONE, matrix, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    return graph.reshape(product, (1, -1, out_features))
