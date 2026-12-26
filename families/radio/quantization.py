# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""C-RADIO-owned FP8 TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) is self-quantization of the original checkpoint, because no
ModelOpt FP8 checkpoint exists for C-RADIO. Weights are quantized at build time, one
projection at a time, while the graph is built: ``scale = max(abs(weight)) / 448`` (448 is
the largest finite e4m3 value) with a floor of ``2**-24`` so a near-zero weight never gets a
zero scale. FP8 weights are never stored. The activation scale of each projection input
needs real data, so it was calibrated once offline with ``calibrate_fp8_scales.py``
(ModelOpt ``FP8_DEFAULT_CFG``, max calibration over COCO validation images) and is read
from ``fp8_activation_scales.json``, one table per model config. Users do not run
calibration. Each quantized projection becomes ``activation -> Quantize -> Dequantize ->
MatMul`` with ``FP8 weight -> Dequantize`` on the other input.

Recipe (the public ViT recipes of ModelOpt and TensorRT): the fused query/key/value
projection, the attention output projection and the two MLP projections of every block except
the blocks in ``UNQUANTIZED_BLOCKS``. The query, key and value rows of ``attn.qkv`` are three
matmuls in the graph; they share the one input scale of ``attn.qkv`` and each gets its own
weight scale. The patch convolution, the position table, the layer norms (including the MLP
norm), the GELU and the attention matmuls are not quantized. A projection whose calibrated
input scale is more than 20 times the median of its kind (the same projection in every block)
is stored as ``null`` in the table and is not quantized; so are the projections of the
``UNQUANTIZED_BLOCKS``.

A model config with no table, or a projection with no entry in the table (a ``null`` entry
is an explicit entry), raises and names the calibration tool: there is no silent fallback.
The Dequantize layers and the matmul run in the work precision of the engine (fp16).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: a near-zero weight would otherwise get scale 0 and NaN on 0/0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"

_SUPPORTED = ("fp8",)
BLOCK_PROJECTIONS = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
# A projection whose input scale exceeds this multiple of the median of its kind stays unquantized.
OUTLIER_RATIO = 20.0
# Blocks whose projections stay unquantized, per model config. Quantized alone (PyTorch fake
# quantization, 32 ImageNet validation images), the first block and the last five blocks each
# move the patch features by 3.7% to 5.4% (relative L2), every other block by 0.7% to 2.6%.
# Leaving these six blocks unquantized halves the error of the FP8 engine against the
# reference (13.1% to 6.7% on 128 COCO validation images) for 4% of its speed.
UNQUANTIZED_BLOCKS = {"radio-h1280-l32-i5120-n16-s432": (0, 27, 28, 29, 30, 31)}


def quantize_fp8_weight(weight_fp32: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with a single scalar scale.

    Returns the raw fp8 bytes and ``scale = max(max(abs(weight)) / 448, 2**-24)``; the same
    scale is the dequantize scale in the engine.
    """
    weight_fp32 = np.asarray(weight_fp32, dtype=np.float32)
    amax = float(np.abs(weight_fp32).max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has no finite amax to scale from")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(weight_fp32 / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def _scale_const(network, value: float, dtype: trt.DataType):
    """One-element constant holding a Q/DQ scale in the Dequantize output type."""
    np_dtype = np.float16 if dtype == trt.float16 else np.float32
    data = np.asarray([value], dtype=np_dtype)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass
class RadioQuantContext:
    """Static activation scales per projection; weights are quantized while the graph is built."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    @property
    def has_fp8_weights(self) -> bool:
        """True when any projection is FP8 (selects the FP8 build options)."""
        return bool(self.input_scales)

    def matmul(self, name: str, weight: np.ndarray):
        """The FP8 matmul ``(network, activation) -> output`` for projection ``name``, or None.

        ``name`` is the checkpoint name without ``.weight`` (for example
        ``model.blocks.3.mlp.fc1``); ``weight`` is the ``[out_features, in_features]`` float32
        tensor (one third of ``attn.qkv`` for a query, key or value matmul).
        """
        if name not in self.input_scales:
            return None
        input_scale = self.input_scales[name]

        def run(network, activation):
            return self._fp8_matmul(network, activation, input_scale, weight)

        return run

    def _fp8_matmul(self, network, activation, input_scale: float, weight: np.ndarray):
        dtype = activation.dtype
        if dtype not in (trt.float16, trt.float32):
            raise ValueError(f"radio FP8 needs fp16 or fp32 activations, got {dtype}")
        packed, weight_scale = quantize_fp8_weight(weight)
        out_features, in_features = packed.shape
        rank = len(tuple(activation.shape))
        shape = (1,) * max(0, rank - 2) + (out_features, in_features)
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(packed)
        w_fp8 = trt.Weights(trt.DataType.FP8, packed.ctypes.data, out_features * in_features)
        w_const = network.add_constant(shape, w_fp8).get_output(0)
        w_dequant = network.add_dequantize(
            w_const, _scale_const(network, weight_scale, dtype), dtype
        )
        act_scale = _scale_const(network, input_scale, dtype)
        a_quant = network.add_quantize(activation, act_scale, trt.DataType.FP8)
        a_dequant = network.add_dequantize(a_quant.get_output(0), act_scale, dtype)
        return network.add_matrix_multiply(
            a_dequant.get_output(0),
            trt.MatrixOperation.NONE,
            w_dequant.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)


def scale_key(hidden: int, layers: int, mlp_width: int, heads: int, image_size: int) -> str:
    """Key of a model config's table in the activation-scale file."""
    return f"radio-h{hidden}-l{layers}-i{mlp_width}-n{heads}-s{image_size}"


def projections(layers: int) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantizable projection."""
    return [f"model.blocks.{index}.{stem}" for index in range(layers) for stem in BLOCK_PROJECTIONS]


def load_activation_scales(key: str) -> dict[str, float | None]:
    """Return the committed activation scales for ``key``, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"radio FP8 build requires {path}, which was not found") from error
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run families/radio/calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def make_quant_context(
    weights: dict, key: str, layers: int, quantization: str
) -> RadioQuantContext:
    """Check the stored scales against the model and the checkpoint; weights stay float32 here."""
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"radio supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    activation_scales = load_activation_scales(key)
    names = projections(layers)
    missing = sorted(set(names) - set(activation_scales))
    unused = sorted(set(activation_scales) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {key!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            "Re-run families/radio/calibrate_fp8_scales.py for this model config."
        )
    if any(name.endswith(("weight_scale", "input_scale")) for name in weights):
        raise ValueError(
            "the radio checkpoint is already quantized; fp8 self-quantization needs "
            "the original checkpoint"
        )
    scales: dict[str, float] = {}
    for name in names:
        value = activation_scales[name]
        if value is None:
            continue  # outlier projection, stays unquantized
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"FP8 activation scale of {name!r} must be finite and positive")
        if f"{name}.weight" not in weights:
            raise ValueError(f"radio checkpoint has no {name}.weight")
        scales[name] = float(value)
    if not scales:
        raise RuntimeError("radio FP8 self-quantization matched no projection in the checkpoint")
    return RadioQuantContext(scales)
