# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HyperCLOVAX-owned FP8 self-quantization and TensorRT Q/DQ graph context.

No ModelOpt FP8 or NVFP4 checkpoint of HyperCLOVAX-SEED-Think-14B is published, so
``quantization="fp8"`` quantizes the original checkpoint (BF16 values stored as FP32) at build
time, one projection at a time; quantized weights are never stored. FP8 weights are per-tensor
e4m3 with ``scale = max(max(abs(weight)) / 448, 2**-24)`` (448 is the largest finite e4m3
value; the floor keeps an all-zero weight finite). The static per-tensor activation scale of
each projection input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max calibration) and is read from
``fp8_activation_scales.json`` under the model config key. Users do not run calibration.

Recipe (dense text LLM): q, k, v, o, gate, up and down projections of every decoder layer.
A projection whose input scale is above 20x the median of its kind is an outlier: the table
stores ``null`` for it and it stays BF16. The embedding, the LM head, the norms and the
attention products are not quantized. Each quantized projection becomes::

    activation -> BF16 -> Quantize -> Dequantize(bf16) -> MatMul -> FP32
    FP8 weight -> Dequantize(bf16) -----------------------^

A projection with no table entry, or a table whose projections do not match the checkpoint,
is an error: there is no silent unquantized fallback.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tensorrt as trt

from .model import BF16, PROJECTIONS

FP8_E4M3_MAX = 448.0
# Smallest weight scale: keeps an all-zero (or nearly zero) weight finite after the division.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
CALIBRATION_TOOL = "python -m families.hyperclovax.calibrate_fp8_scales"
_SUPPORTED = ("fp8",)


def scale_key(config) -> str:
    """Key of this model's entry in the activation-scale file, from the checkpoint config."""
    return (
        f"hyperclovax-h{config['hidden_size']}-l{config['num_hidden_layers']}"
        f"-i{config['intermediate_size']}"
    )


def projections(config) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantizable projection."""
    return [
        f"model.layers.{layer}.{stem}"
        for layer in range(config["num_hidden_layers"])
        for stem in PROJECTIONS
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
class HyperClovaXQuantContext:
    """Routes the quantized projections through Q/DQ; others stay BF16.

    ``keep_alive`` holds every buffer a ``trt.Weights`` points to; keep the context alive until
    the engine build ends.
    """

    entries: dict[str, _Entry]
    keep_alive: list = field(default_factory=list)

    def matmul(self, name):
        """The FP8 matmul for ``name`` (``(network, bf16 input) -> bf16 output``), or None."""
        entry = self.entries.get(name)
        if entry is None:
            return None
        return lambda network, activation: _fp8_matmul(network, activation, entry, self.keep_alive)

    def configure(self, options) -> None:
        """Keep layer names so the plan inspector shows which kernels run."""
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """FP8 e4m3 bytes of one ``[out, in]`` float32 torch weight and its per-tensor scale."""
    import torch

    amax = float(weight.abs().max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has a non-finite amax")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    packed = (weight / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return np.ascontiguousarray(packed.view(torch.uint8).cpu().numpy()), scale


def load_activation_scales(config) -> dict[str, float | None]:
    """The committed activation scales of this model config, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"HyperCLOVAX FP8 build requires {path}, which was not found") from error
    key = scale_key(config)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            f"Run `{CALIBRATION_TOOL}` for this model config."
        )
    return table[key]


def make_quant_context(weights: dict, config, quantization: str) -> HyperClovaXQuantContext:
    """Quantize the BF16 projections one at a time and pair them with the stored scales."""
    import torch

    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"hyperclovax supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    scales = load_activation_scales(config)
    names = projections(config)
    missing = sorted(set(names) - set(scales))
    unused = sorted(set(scales) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {scale_key(config)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            f"Re-run `{CALIBRATION_TOOL}` for this model config."
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    entries = {}
    for name in names:
        if f"{name}.weight_scale" in weights or f"{name}.input_scale" in weights:
            raise ValueError(f"{name} is already quantized; FP8 self-quantization needs BF16")
        input_scale = scales[name]
        if input_scale is None:
            continue  # outlier projection: stays BF16
        if (
            isinstance(input_scale, bool)
            or not isinstance(input_scale, (int, float))
            or not math.isfinite(input_scale)
            or input_scale <= 0
        ):
            raise ValueError(f"{name}: activation scale {input_scale!r} is not finite and positive")
        raw = weights[f"{name}.weight"]
        if raw.dtype != BF16:
            raise ValueError(f"{name}.weight must be BF16 for FP8 quantization, got {raw.dtype}")
        weight = torch.from_numpy(np.ascontiguousarray(raw).view(np.uint16)).view(torch.bfloat16)
        weight = weight.to(device).float()
        packed, weight_scale = quantize_fp8_weight(weight)
        entries[name] = _Entry(float(input_scale), packed, weight_scale)
        del weight
    if not entries:
        raise RuntimeError("HyperCLOVAX FP8 self-quantization matched no projection")
    return HyperClovaXQuantContext(entries)
