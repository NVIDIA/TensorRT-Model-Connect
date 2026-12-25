# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BioGPT-owned FP8 TensorRT Q/DQ graph context.

This is self-quantization of the original checkpoint, because no ModelOpt FP8 checkpoint of
BioGPT exists. Weights are quantized at build time, one projection at a time, while the graph
is built; quantized weights are never stored. The activation scale of each projection input
needs real data, so it was calibrated once offline with ``calibrate_fp8_scales.py`` (ModelOpt
``FP8_DEFAULT_CFG``, max calibration over WikiText-2 training text) and is read from
``fp8_activation_scales.json``, one table per model config. Users do not run calibration.

``quantization="fp8"``: the attention output projection and the MLP output projection
(``fc2``) of every layer, W8A8 with one scale per tensor:
``weight_scale = max(abs(weight)) / 448`` (floor ``2**-24``) and the stored static input scale.
Each projection becomes ``activation -> Quantize -> Dequantize -> MatMul`` with
``FP8 weight -> Dequantize`` on the other input. The FP8 Dequantize layers and the matmul are
FP32 and the product is cast back to the compute type: with fp16 Dequantize layers the
one-row GEMM keeps its unscaled result in fp16 and every logit was non-finite.

Not quantized, from a per-projection sensitivity study against the FP32 model (KL on
WikiText-2 test text; this recipe 0.0029): the query and key projections (each alone 0.033),
``fc1`` (alone 0.0049; with it the KL is 0.0078 and top-1 agreement drops from 96% to 94%),
the value projection (alone 0.0007, but it splits the fused query/key/value GEMM and made the
step slower), the token and position embeddings, the layer norms, the attention matmuls and
the output (language) projection. A projection whose calibrated input scale
is more than 20 times the median of its kind is stored as ``null`` and is not quantized. A
model config with no table, or a projection with no entry in it, raises and names the
calibration tool: there is no silent fallback.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest FP8 weight scale: a near-zero weight would otherwise get scale 0 and NaN on 0/0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"

LAYER_PROJECTIONS = ("self_attn.out_proj", "fc2")
# A projection whose input scale exceeds this multiple of the median of its kind stays unquantized.
OUTLIER_RATIO = 20.0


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
    scaled = np.clip(weight_fp32 / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def _scale_const(network, value: float):
    """One-element FP32 scale constant."""
    return network.add_constant((1,), trt.Weights(np.asarray([value], np.float32))).get_output(0)


@dataclass
class BioGptQuantContext:
    """Static FP8 input scale per quantized projection; weights are quantized while the graph is built."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, name: str) -> bool:
        """True when ``name`` (for example ``biogpt.layers.3.fc1``) is quantized."""
        return name in self.input_scales

    def matmul(self, network, activation, name: str, weight: np.ndarray):
        """``activation @ weight.T`` for the quantized projection ``name``.

        ``activation`` is 2-D in the compute type; ``weight`` is the checkpoint's
        ``[out_features, in_features]`` float32 tensor. The Dequantize layers and the matmul are
        FP32 and the result is cast back to the compute type.
        """
        dtype = activation.dtype
        if dtype not in (trt.float16, trt.bfloat16):
            raise ValueError(f"biogpt fp8 needs fp16 or bf16 activations, got {dtype}")
        packed, weight_scale = quantize_fp8_weight(weight)
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(packed)
        constant = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        weight_tensor = network.add_dequantize(
            constant, _scale_const(network, weight_scale), trt.float32
        ).get_output(0)
        act_scale = _scale_const(network, self.input_scales[name])
        activation = network.add_cast(activation, trt.float32).get_output(0)
        quantized = network.add_quantize(activation, act_scale, trt.DataType.FP8).get_output(0)
        activation = network.add_dequantize(quantized, act_scale, trt.float32).get_output(0)
        output = network.add_matrix_multiply(
            activation, trt.MatrixOperation.NONE, weight_tensor, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        return network.add_cast(output, dtype).get_output(0)


def scale_key(config: dict) -> str:
    """Key of this model's table in the activation-scale file, from the checkpoint config."""
    return (
        f"biogpt-h{config['hidden_size']}-l{config['num_hidden_layers']}"
        f"-i{config['intermediate_size']}"
    )


def projections(config: dict) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantizable projection the graph uses."""
    return [
        f"biogpt.layers.{layer}.{stem}"
        for layer in range(config["num_hidden_layers"])
        for stem in LAYER_PROJECTIONS
    ]


def load_activation_scales(config: dict) -> dict[str, float | None]:
    """Return the committed activation scales for this model config, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"biogpt quantized build requires {path}, which was not found"
        ) from error
    key = scale_key(config)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated activation scales for {key!r}; available: {sorted(table)}. "
            "Run families/biogpt/calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def make_quant_context(weights: dict, config: dict) -> BioGptQuantContext:
    """Check the stored scales against the model and the checkpoint; weights stay float32 here."""
    activation_scales = load_activation_scales(config)
    names = projections(config)
    missing = sorted(set(names) - set(activation_scales))
    unused = sorted(set(activation_scales) - set(names))
    if missing or unused:
        raise ValueError(
            f"scale table {scale_key(config)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            "Re-run families/biogpt/calibrate_fp8_scales.py for this model config."
        )
    if any(name.endswith(("weight_scale", "input_scale", "weight_scale_2")) for name in weights):
        raise ValueError(
            "the biogpt checkpoint is already quantized; self-quantization needs the original checkpoint"
        )
    chosen: dict[str, float] = {}
    for name in names:
        value = activation_scales[name]
        if value is None:
            continue  # outlier projection, stays unquantized
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"activation scale of {name!r} must be finite and positive")
        if f"{name}.weight" not in weights:
            raise ValueError(f"biogpt checkpoint has no {name}.weight")
        chosen[name] = float(value)
    if not chosen:
        raise RuntimeError("biogpt self-quantization matched no projection in the checkpoint")
    return BioGptQuantContext(chosen)
