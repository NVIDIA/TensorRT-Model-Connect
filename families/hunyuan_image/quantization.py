# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HunyuanImage 2.1 FP8 self-quantization of the denoiser.

No ModelOpt FP8 checkpoint of HunyuanImage 2.1 exists, so ``quantization="fp8"`` quantizes
the original BF16 transformer weights while the denoiser graph is built, one projection at a
time: ``weight scale = max(max(abs(weight)) / 448, 2**-24)`` (448 is the largest finite e4m3
value), rounded to BF16 because the Dequantize layers run in BF16. FP8 weights are never
stored. The input scale of each projection needs real data, so it was calibrated once offline
with ``calibrate_fp8_scales.py`` (max of ``abs(input)`` over every denoising step of real
prompts through the Diffusers pipeline) and is read from ``fp8_activation_scales.json``, one
table per model config. Users do not run calibration. A quantized projection becomes
``activation -> Quantize -> Dequantize -> MatMul`` with ``FP8 weight -> Dequantize`` on the
other input, all in BF16, followed by the usual BF16 bias.

Recipe (public image DiT recipes: q/k/v and the feed-forward projections): see
``DUAL_PROJECTIONS`` and ``SINGLE_PROJECTIONS``. These stay BF16: the adaLN modulation
projections, the token refiner, the embedders, the final layer, the text encoders, the VAE,
and every projection that reads the attention output (``attn.to_out.0`` and
``attn.to_add_out`` of the dual-stream blocks, ``proj_out`` of the single-stream blocks):
an FP8 Quantize right after fused attention does not build on TensorRT 11.5. A projection
whose calibrated input scale is more than 20 times the median of its kind is stored as
``null`` and stays BF16.

A model config with no table, or a projection with no entry in the table, raises and names
the calibration tool: there is no silent fallback.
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
OUTLIER_RATIO = 20.0
DUAL_PROJECTIONS = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.add_q_proj",
    "attn.add_k_proj",
    "attn.add_v_proj",
    "ff.net.0.proj",
    "ff.net.2",
    "ff_context.net.0.proj",
    "ff_context.net.2",
)
SINGLE_PROJECTIONS = ("attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp")


def _bf16(value: float) -> float:
    return float(np.float32(ml_dtypes.bfloat16(np.float32(value))))


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one ``[out, in]`` weight to FP8 e4m3 bytes with one BF16-exact scale."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has no finite amax to scale from")
    scale = _bf16(max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR))
    scaled = np.clip(weight / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def projections(config: dict) -> list[str]:
    """Checkpoint names (without ``.weight``) of every projection the recipe covers."""
    names = [
        f"transformer_blocks.{i}.{stem}"
        for i in range(config["num_layers"])
        for stem in DUAL_PROJECTIONS
    ]
    return names + [
        f"single_transformer_blocks.{i}.{stem}"
        for i in range(config["num_single_layers"])
        for stem in SINGLE_PROJECTIONS
    ]


def scale_key(config: dict) -> str:
    """Key of this model's table in the activation-scale file."""
    return (
        f"hunyuan_image-h{config['num_attention_heads'] * config['attention_head_dim']}"
        f"-d{config['num_layers']}-s{config['num_single_layers']}"
    )


@dataclass
class QuantContext:
    """Static input scales per projection; weights are quantized while the graph is built."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def matmul(self, network, activation, name: str, weight: np.ndarray):
        """BF16 ``activation @ weight.T`` with an FP8 weight and the static scale of ``name``."""
        if activation.dtype != trt.bfloat16:
            raise ValueError(f"hunyuan_image FP8 needs BF16 activations, got {activation.dtype}")
        packed, weight_scale = quantize_fp8_weight(weight)
        out_features, in_features = packed.shape
        shape = (1,) * (len(activation.shape) - 2) + (out_features, in_features)
        self.keep_alive.append(packed)
        w = network.add_constant(
            shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = network.add_dequantize(w, self._scale(network, weight_scale), trt.bfloat16)
        scale = self._scale(network, self.input_scales[name])
        a = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(a, scale, trt.bfloat16)
        return network.add_matrix_multiply(
            a.get_output(0),
            trt.MatrixOperation.NONE,
            w.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)

    def _scale(self, network, value: float):
        data = np.asarray([value], dtype=ml_dtypes.bfloat16)
        self.keep_alive.append(data)
        weights = trt.Weights(trt.bfloat16, data.ctypes.data, 1)
        return network.add_constant((1,), weights).get_output(0)


def load_activation_scales(config: dict, path: Path | None = None) -> dict[str, float | None]:
    """Return the committed input scales for this model config, or raise when none exist."""
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run families/hunyuan_image/calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def make_quant_context(weights: dict, config: dict) -> QuantContext:
    """Check the stored scales against the transformer config and checkpoint."""
    table = load_activation_scales(config)
    names = projections(config)
    missing = sorted(set(names) - set(table))
    unused = sorted(set(table) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {scale_key(config)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            "Re-run families/hunyuan_image/calibrate_fp8_scales.py for this model config."
        )
    if any(name.endswith(("weight_scale", "input_scale")) for name in weights):
        raise ValueError(
            "the hunyuan_image checkpoint is already quantized; fp8 self-quantization needs "
            "the original checkpoint"
        )
    scales = {}
    for name in names:
        value = table[name]
        if value is None:
            continue  # outlier projection, stays BF16
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"FP8 activation scale of {name!r} must be finite and positive")
        if f"{name}.weight" not in weights:
            raise ValueError(f"hunyuan_image checkpoint has no {name}.weight")
        scales[name] = _bf16(value)
    if not scales:
        raise RuntimeError("hunyuan_image FP8 matched no projection in the checkpoint")
    return QuantContext(scales)
