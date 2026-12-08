# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PixArt-owned FP8 self-quantization of the T5 text encoder.

``quantization="fp8"`` quantizes the original T5 encoder at build time; no FP8 checkpoint is
needed or written. Quantized (``T5_PROJECTIONS``), in each encoder block ``encoder.block.N``:
the self-attention ``q``, ``k``, ``v`` and the feed-forward ``wi_0``, ``wi_1``, ``wo`` linears.
Each one becomes::

    activation (fp32) -> Quantize -> Dequantize(fp32) -> MatMul
    FP8 weight -> Dequantize(fp32) ----------------------^

The T5 graph stays in fp32 (``fp32_layers=[0]``, as in the default manifests): the fp16 T5-XXL
graph overflows, with or without FP8. The weight scale is per tensor, ``max(abs(weight)) /
448`` (448 is the largest finite e4m3 value), computed at build time one projection at a time;
nothing FP8 is stored. The input scale is static and per tensor: ModelOpt ``FP8_DEFAULT_CFG``
(max calibration) over the calibration prompts, stored in ``fp8_activation_scales.json`` by
``calibrate_fp8_scales.py``. Users do not run calibration.

Kept unquantized on purpose (measured, see README): the token embedding, the relative attention
bias, the layer norms and the final norm, the attention output projection ``o`` (TensorRT 11.4
has no FP8 implementation right after the fused attention), the DiT (its FP8 linears move the
images more than the T5 does for little speed) and the VAE decoder.

A projection whose input scale is more than 20 times the median of the same projection in the
other blocks has a massive activation: its entry is ``null`` and it stays unquantized on
purpose. A projection missing from the file is an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED = ("fp8",)
# T5 projections of one block (weight names are ``encoder.block.N.<stem>``, as in the checkpoint).
T5_PROJECTIONS = (
    "layer.0.SelfAttention.q",
    "layer.0.SelfAttention.k",
    "layer.0.SelfAttention.v",
    "layer.1.DenseReluDense.wi_0",
    "layer.1.DenseReluDense.wi_1",
    "layer.1.DenseReluDense.wo",
)
# Smallest normal fp16 value: smaller scales are refused as a sign of a broken calibration.
_FP16_MIN_NORMAL = 2.0**-14


def t5_projection_names(num_layers: int) -> list[str]:
    """Names (``encoder.block.N.<stem>``) of every quantized T5 projection."""
    return [f"encoder.block.{i}.{stem}" for i in range(num_layers) for stem in T5_PROJECTIONS]


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def t5_scale_key(d_model: int, num_layers: int, d_ff: int, weights) -> str:
    """Key of this checkpoint's entry in the activation-scale file.

    The T5 config values that change the activation ranges, plus the weight sums (5
    significant digits) of the first block's query and feed-forward output projections, so a
    T5 encoder of the same config with other weights does not reuse the table.
    """
    return (
        f"t5-d{int(d_model)}-l{int(num_layers)}-f{int(d_ff)}"
        f"-w{_abs_sum(weights['encoder.block.0.layer.0.SelfAttention.q.weight']):.4e}"
        f"-{_abs_sum(weights['encoder.block.0.layer.1.DenseReluDense.wo.weight']):.4e}"
    )


def quantize_fp8_weight(weight_fp32: np.ndarray) -> tuple[np.ndarray, float]:
    """Raw fp8_e4m3 bytes of one weight and its per-tensor scale ``max(abs(weight)) / 448``."""
    amax = float(np.abs(weight_fp32).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(np.asarray(weight_fp32, dtype=np.float32) / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def load_activation_scales(key: str) -> dict[str, float | None]:
    """The committed input scales of this checkpoint, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this checkpoint."
        )
    return table[key]


@dataclass
class PixArtQuantContext:
    """Routes the quantized projections through FP8 Q/DQ; others stay unquantized."""

    scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, name: str) -> bool:
        """True when ``name`` (for example ``encoder.block.3.layer.0.SelfAttention.k``) is."""
        return name in self.scales

    def _scale(self, network, value: float):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), trt.Weights(array)).get_output(0)

    def matmul(self, network, x, w_io: np.ndarray, name: str):
        """``x @ w_io`` for an fp32 ``x`` of shape ``[rows, in]`` with an FP8 weight.

        ``w_io`` is the engine's ``[in, out]`` weight. Both Dequantize layers output fp32, so
        the FP8 GEMM writes fp32 like the fp32 GEMM it replaces.
        """
        if x.dtype != trt.float32:
            raise ValueError(f"FP8 projection {name} needs an fp32 input, got {x.dtype}")
        in_dim, out_dim = w_io.shape
        packed, weight_scale = quantize_fp8_weight(np.asarray(w_io, dtype=np.float32))
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(packed)
        w_const = network.add_constant(
            (in_dim, out_dim),
            trt.Weights(trt.DataType.FP8, packed.ctypes.data, in_dim * out_dim),
        ).get_output(0)
        w_dequant = network.add_dequantize(
            w_const, self._scale(network, weight_scale), trt.float32
        ).get_output(0)
        act_scale = self._scale(network, self.scales[name])
        a_quant = network.add_quantize(x, act_scale, trt.DataType.FP8).get_output(0)
        a_dequant = network.add_dequantize(a_quant, act_scale, trt.float32).get_output(0)
        return network.add_matrix_multiply(
            a_dequant, trt.MatrixOperation.NONE, w_dequant, trt.MatrixOperation.NONE
        ).get_output(0)


def configure_build(trt_config) -> None:
    """Keep layer names and tactics in a quantized plan so the FP8 kernels can be inspected."""
    trt_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def calibrate_t5(
    weights,
    *,
    d_model: int,
    num_layers: int,
    d_ff: int,
    quantization: str,
    quantized_checkpoint: bool = False,
) -> PixArtQuantContext:
    """Pair the committed T5 activation scales with the checkpoint, after validating it."""
    if quantization not in SUPPORTED:
        raise NotImplementedError(
            f"PixArt supports quantization {list(SUPPORTED)} or none; got {quantization!r}"
        )
    if quantized_checkpoint:
        raise ValueError(
            "the text encoder is already quantized; FP8 self-quantization needs the original"
        )
    table = load_activation_scales(t5_scale_key(d_model, num_layers, d_ff, weights))
    names = t5_projection_names(num_layers)
    unexpected = sorted(set(table) - set(names))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for projections that are not quantized, "
            f"for example {unexpected[0]}; run calibrate_fp8_scales.py"
        )
    scales: dict[str, float] = {}
    for name in names:
        if name not in table:
            raise ValueError(
                f"{name} has no activation scale in {ACTIVATION_SCALES_FILENAME}; "
                "run calibrate_fp8_scales.py"
            )
        scale = table[name]
        if scale is None:
            continue  # massive activation, left unquantized by the calibration
        if f"{name}.weight" not in weights:
            raise ValueError(f"checkpoint has no weight for {name}")
        if not np.isfinite(scale) or scale < _FP16_MIN_NORMAL:
            raise ValueError(f"activation scale of {name} must be finite and >= 2**-14")
        scales[name] = float(scale)
    if not scales:
        raise RuntimeError("PixArt FP8 self-quantization matched no T5 projection")
    return PixArtQuantContext(scales=scales)


def is_quantized_checkpoint(component_config: dict) -> bool:
    """True when the text encoder config declares a quantized checkpoint."""
    return bool(component_config.get("quantization_config"))
