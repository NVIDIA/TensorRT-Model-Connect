# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""imagegpt-owned FP8 self-quantization of the feed-forward linears.

FP8 (``quantization="fp8"``, fp16 precision) quantizes the original checkpoint at build
time, because no FP8 checkpoint of ImageGPT exists. Each weight is quantized on its own:
``scale = max(abs(weight)) / 448`` (448 is the largest finite e4m3 value), and the FP8 bytes
are fed to the engine as a constant. FP8 weights are never stored. The activation scale of
each projection input was calibrated once offline with ``calibrate_fp8_scales.py`` (max
calibration on COCO validation images) and is read from ``fp8_activation_scales.json``.
Users do not run calibration.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul
    FP8 weight -> Dequantize(fp16) -----------------^

The recipe (``RECIPE_STEMS``) is the two feed-forward linears (``mlp.c_fc``, ``mlp.c_proj``)
of every layer. The attention linears (``attn.c_attn``, ``attn.c_proj``) stay fp16: in FP8
they change more features than both feed-forward linears together (see the README). A
projection whose scale entry is ``null`` stays fp16 on purpose (an input above 20 times the
median of its kind, or an all-zero input); a recipe projection missing from the file is an
error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
OUTLIER_RATIO = 20.0
RECIPE_STEMS = ("mlp.c_fc", "mlp.c_proj")
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14
_QUANTIZED_SUFFIXES = (".weight_scale", ".input_scale", ".weight_scale_2")


@dataclass(frozen=True)
class FP8Weight:
    """One ``[in, out]`` projection weight as raw fp8_e4m3 bytes with one per-tensor scale."""

    packed: np.ndarray
    weight_scale: float


@dataclass
class QuantContext:
    """Routes the recipe projections through FP8 Q/DQ; the others stay fp16."""

    input_scales: dict[str, float]
    weights: dict[str, FP8Weight]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, module: str) -> bool:
        """True when ``module`` (for example ``transformer.h.3.mlp.c_fc``) is an FP8 GEMM."""
        return module in self.weights

    def _scale(self, network, value: float):
        import tensorrt as trt

        data = np.asarray([value], dtype=np.float16)
        self.keep_alive.append(data)
        return network.add_constant((1,), trt.Weights(data)).get_output(0)

    def matmul(self, network, activation, module: str):
        """``activation @ weight`` of ``module`` through FP8 Q/DQ; fp16 in and out."""
        import tensorrt as trt

        if activation.dtype != trt.float16:
            raise ValueError(f"imagegpt FP8 needs an fp16 activation, got {activation.dtype}")
        scale = self._scale(network, self.input_scales[module])
        quantized = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        dequantized = network.add_dequantize(quantized, scale, trt.float16).get_output(0)
        weight = self.weights[module]
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(weight.packed)
        constant = network.add_constant(
            (1, *weight.packed.shape),
            trt.Weights(trt.DataType.FP8, weight.packed.ctypes.data, weight.packed.size),
        ).get_output(0)
        matrix = network.add_dequantize(
            constant, self._scale(network, weight.weight_scale), trt.float16
        ).get_output(0)
        return network.add_matrix_multiply(
            dequantized, trt.MatrixOperation.NONE, matrix, trt.MatrixOperation.NONE
        ).get_output(0)


def projection_names(cfg, stems=RECIPE_STEMS) -> list[str]:
    """Checkpoint module names (without ``.weight``) of the given linears of every layer."""
    return [f"transformer.h.{index}.{stem}" for index in range(cfg["n_layer"]) for stem in stems]


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(cfg, weights) -> str:
    """Key of this checkpoint's entry in the activation-scale file.

    The key holds the model config values and, because checkpoints of one model config
    differ in training, the sums of absolute values (5 significant digits) of the token
    embedding and the first feed-forward weight.
    """
    inner = cfg.get("n_inner") or 4 * cfg["n_embd"]
    return (
        f"imagegpt-d{cfg['n_embd']}-l{cfg['n_layer']}-h{cfg['n_head']}-i{inner}"
        f"-v{cfg['vocab_size']}-w{_abs_sum(weights['transformer.wte.weight']):.4e}"
        f"-{_abs_sum(weights['transformer.h.0.mlp.c_fc.weight']):.4e}"
    )


def quantize_fp8_weight(weight: np.ndarray) -> FP8Weight:
    """Quantize one ``[in, out]`` weight to e4m3 with a single scale (layout kept)."""
    import ml_dtypes

    matrix = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(matrix).max()) if matrix.size else 0.0
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(matrix / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8))
    return FP8Weight(packed, scale)


def load_activation_scales(cfg, weights, path: Path | None = None) -> dict[str, float | None]:
    """The committed activation scales of this checkpoint, or raise when there are none."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME if path is None else path
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(cfg, weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run python -m families.imagegpt.calibrate_fp8_scales for this checkpoint."
        )
    return table[key]


def quant_context(cfg, weights, quantization: str, *, precision: str, scales=None):
    """Quantize the recipe projections of the loaded weights and pair them with their scales.

    ``scales`` replaces the committed table (tests). A recipe projection without an entry,
    or an entry for a projection this model config does not have, is an error.
    """
    if quantization != "fp8":
        raise NotImplementedError(
            f"imagegpt supports quantization fp8 or none; got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"imagegpt FP8 needs precision fp16, got {precision!r}")
    if any(str(key).endswith(_QUANTIZED_SUFFIXES) for key in weights):
        raise ValueError("the checkpoint is already quantized; FP8 needs the original")
    table = load_activation_scales(cfg, weights) if scales is None else scales
    names = projection_names(cfg)
    unexpected = sorted(set(table) - set(names))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has a scale for {unexpected[0]}, which is not a recipe "
            "projection of this model config; run calibrate_fp8_scales.py"
        )
    input_scales, packed = {}, {}
    for name in names:
        if name not in table:
            raise ValueError(f"{name} has no activation scale in {ACTIVATION_SCALES_FILENAME}")
        scale = table[name]
        if scale is None:
            continue  # left in fp16 on purpose by the calibration
        if not np.isfinite(scale) or scale < _FP16_MIN_NORMAL:
            raise ValueError(f"activation scale of {name} must be finite and at least 2**-14")
        weight = quantize_fp8_weight(weights[f"{name}.weight"])
        if weight.weight_scale < _FP16_MIN_NORMAL:
            raise ValueError(f"FP8 weight scale of {name} is below the smallest normal fp16")
        input_scales[name] = float(scale)
        packed[name] = weight
    if not packed:
        raise RuntimeError("imagegpt FP8 matched no projection of the checkpoint")
    return QuantContext(input_scales, packed)
