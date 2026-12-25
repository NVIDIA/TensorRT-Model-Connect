# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Seed-OSS-owned FP8 self-quantization and TensorRT Q/DQ graph context.

No ModelOpt FP8 checkpoint of Hermes-4.3-36B is published (the community FP8 export uses
compressed-tensors with dynamic per-token activations, which TensorRT cannot build), so
``quantization="fp8"`` quantizes the original BF16 checkpoint at build time, one
projection at a time; quantized weights are never stored. FP8 weights are per-tensor e4m3
with ``scale = max(max(abs(weight)) / 448, 2**-24)`` (448 is the largest finite e4m3 value;
the floor keeps an all-zero weight finite). The static per-tensor activation scale of each
projection input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max calibration) and is read from
``fp8_activation_scales.json`` under the model config key. Users do not run calibration.

Recipe (dense text LLM): q, k, v, o, gate, up and down projections of every decoder layer.
A projection whose input scale is above 20x the median of its kind is an outlier: the table
stores ``null`` for it and it stays BF16. The embedding, the LM head, the norms and the
attention products are not quantized. Each quantized projection becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (-> + bias in FP32 for q, k, v)
    FP8 weight -> Dequantize(bf16) ---------------^

A projection with no table entry, or a table whose projections do not match the
checkpoint, is an error: there is no silent unquantized fallback.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: keeps an all-zero (or nearly zero) weight finite after the division.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
CALIBRATION_TOOL = "python -m families.seed_oss.calibrate_fp8_scales"
LAYER_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
_SUPPORTED = ("fp8",)


def scale_key(cfg) -> str:
    """Key of this model's entry in the activation-scale file, from the resolved config."""
    return f"seed_oss-h{cfg.width}-l{cfg.layers}-i{cfg.intermediate}"


def projections(cfg) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantizable projection."""
    return [
        f"model.layers.{layer}.{stem}" for layer in range(cfg.layers) for stem in LAYER_PROJECTIONS
    ]


@dataclass(frozen=True)
class _Entry:
    """Static activation scale and FP8 weight of one quantized projection."""

    input_scale: float
    packed: np.ndarray  # [out, in] raw e4m3 bytes
    weight_scale: float


def _scalar(network, value: float, keep_alive: list):
    data = np.asarray([value], dtype=np.float32)
    keep_alive.append(data)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


def _fp8_matmul(network, activation, entry: _Entry, keep_alive: list):
    """``activation @ weight.T`` with an FP8 weight and a static FP8 activation scale."""
    n, k = entry.packed.shape
    work = activation.dtype
    keep_alive.append(entry.packed)
    weight = network.add_constant(
        (n, k), trt.Weights(trt.DataType.FP8, entry.packed.ctypes.data, n * k)
    ).get_output(0)
    w_dq = network.add_dequantize(weight, _scalar(network, entry.weight_scale, keep_alive), work)
    a_scale = _scalar(network, entry.input_scale, keep_alive)
    a_q = network.add_quantize(activation, a_scale, trt.DataType.FP8).get_output(0)
    a_dq = network.add_dequantize(a_q, a_scale, work).get_output(0)
    return network.add_matrix_multiply(
        a_dq, trt.MatrixOperation.NONE, w_dq.get_output(0), trt.MatrixOperation.TRANSPOSE
    ).get_output(0)


@dataclass(frozen=True)
class SeedOssQuantContext:
    """Routes the quantized projections through Q/DQ; others stay BF16."""

    entries: dict[str, _Entry]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, name: str) -> bool:
        """True when ``name`` (for example ``model.layers.3.mlp.up_proj``) is FP8."""
        return name in self.entries

    def matmul(self, name):
        """The FP8 matmul for ``name`` (``(network, input) -> output``), or None."""
        entry = self.entries.get(name)
        if entry is None:
            return None
        return lambda network, activation: _fp8_matmul(network, activation, entry, self.keep_alive)

    def configure(self, settings) -> None:
        """Keep layer names so the plan inspector shows which kernels run."""
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """FP8 e4m3 bytes of one ``[out, in]`` float32 torch weight and its per-tensor scale."""
    import torch

    amax = float(weight.abs().max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has a non-finite amax")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    packed = (weight / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return np.ascontiguousarray(packed.view(torch.uint8).cpu().numpy()), scale


def load_activation_scales(cfg) -> dict[str, float | None]:
    """The committed activation scales of this model config, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"Seed-OSS quantized build requires {path}, which was not found"
        ) from error
    key = scale_key(cfg)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            f"Run `{CALIBRATION_TOOL}` for this model config."
        )
    return table[key]


def make_quant_context(weights: dict, cfg, quantization: str) -> SeedOssQuantContext:
    """Quantize the checkpoint one projection at a time and pair it with the stored scales.

    ``weights`` holds the checkpoint's BF16 tensors as raw ``uint16`` bits.
    """
    import torch

    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"Seed-OSS supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    scales = load_activation_scales(cfg)
    names = projections(cfg)
    missing = sorted(set(names) - set(scales))
    unused = sorted(set(scales) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {scale_key(cfg)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            f"Re-run `{CALIBRATION_TOOL}` for this model config."
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    entries: dict[str, _Entry] = {}
    for name in names:
        if f"{name}.weight_scale" in weights or f"{name}.input_scale" in weights:
            raise ValueError(f"{name} is already quantized; fp8 self-quantization needs BF16")
        input_scale = scales[name]
        if input_scale is None:
            continue  # outlier projection: stays BF16
        if (
            isinstance(input_scale, bool)
            or not isinstance(input_scale, (int, float))
            or not np.isfinite(input_scale)
            or input_scale <= 0
        ):
            raise ValueError(f"{name}: activation scale {input_scale!r} is not finite and positive")
        raw = np.asarray(weights[f"{name}.weight"])
        if raw.dtype != np.uint16:
            raise ValueError(f"{name}.weight must be raw BF16 bits (uint16), got {raw.dtype}")
        weight = torch.from_numpy(np.ascontiguousarray(raw)).view(torch.bfloat16).to(device).float()
        packed, weight_scale = quantize_fp8_weight(weight)
        entries[name] = _Entry(float(input_scale), packed, weight_scale)
        del weight
    if not entries:
        raise RuntimeError("Seed-OSS FP8 self-quantization matched no projection")
    return SeedOssQuantContext(entries)
