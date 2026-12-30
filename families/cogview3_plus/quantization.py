# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CogView3-Plus FP8 self-quantization of the denoiser.

No ModelOpt FP8 checkpoint of CogView3-Plus exists, so ``quantization="fp8"`` quantizes the
original transformer weights while the denoiser plan is built: ``weight scale =
max(max(abs(weight)) / 448, 2**-24)`` (448 is the largest finite e4m3 value), rounded to
bf16 because the Dequantize layers run in bf16. FP8 weights are never stored. The input
scale of each projection needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (max of ``abs(input)`` over every denoising step and both
guidance branches of real prompts through the Diffusers pipeline) and is read from
``fp8_activation_scales.json``, one table per model config. Users do not run calibration.

The denoiser is exported through ONNX, so the quantized projections are rewritten in the
parsed TensorRT network: the bf16 activation of each named ``MatMul`` goes through
``Quantize -> Dequantize`` with its static scale, and its bf16 weight constant is replaced by
``FP8 weight -> Dequantize``. The bias and everything else stay bf16.

Recipe: see ``PROJECTIONS``. The attention output projection (an FP8 Quantize right after
fused attention does not build on TensorRT 11.5), the adaLN modulation projections, the
embedders, the final layer, the T5 encoder and the VAE stay bf16. A model config with no
table, or a projection with no entry in the table, raises and names the calibration tool:
there is no silent fallback.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np

FP8_E4M3_MAX = 448.0
# Smallest weight scale: a near-zero weight would otherwise get scale 0 and NaN on 0/0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
PROJECTIONS = ("attn1.to_q", "attn1.to_k", "attn1.to_v", "ff.net.0.proj", "ff.net.2")
# ONNX node names of the exported denoiser, e.g. /model/transformer_blocks.3/ff/net.2/MatMul.
_NODE = re.compile(r"/transformer_blocks\.(\d+)/(.+)/MatMul$")


def _bf16(value: float) -> float:
    return float(np.float32(ml_dtypes.bfloat16(np.float32(value))))


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 bytes with one bf16-exact per-tensor scale."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has no finite amax to scale from")
    scale = _bf16(max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR))
    scaled = np.clip(weight / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def projections(num_layers: int) -> list[str]:
    """Module names of every projection the recipe covers."""
    return [f"transformer_blocks.{i}.{stem}" for i in range(num_layers) for stem in PROJECTIONS]


def scale_key(config) -> str:
    """Key of this model's table in the activation-scale file."""
    width = config.num_attention_heads * config.attention_head_dim
    return f"cogview3_plus-h{width}-l{config.num_layers}-s512"


def load_activation_scales(config, path: Path | None = None) -> dict[str, float]:
    """Return the committed input scales for this model config, or raise when none exist."""
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run families/cogview3_plus/calibrate_fp8_scales.py for this model config."
        )
    names = projections(config.num_layers)
    scales = table[key]
    missing = sorted(set(names) - set(scales))
    unused = sorted(set(scales) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {key!r} does not match the model: {len(missing)} projections "
            f"without an entry (first: {missing[:3]}), {len(unused)} entries without a "
            f"projection (first: {unused[:3]}). Re-run "
            "families/cogview3_plus/calibrate_fp8_scales.py for this model config."
        )
    for name, value in scales.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"FP8 activation scale of {name!r} must be finite and positive")
    return {name: _bf16(scales[name]) for name in names}


class Fp8Rewrite:
    """Network rewrite that turns the recipe's denoiser products into FP8 products."""

    def __init__(self, transformer, scales: dict[str, float] | None = None):
        if any(
            name.endswith(("weight_scale", "input_scale"))
            for name, _ in transformer.named_buffers()
        ):
            raise ValueError(
                "the cogview3_plus checkpoint is already quantized; fp8 self-quantization "
                "needs the original checkpoint"
            )
        self.scales = load_activation_scales(transformer.config) if scales is None else scales
        modules = dict(transformer.named_modules())
        self.weights = {name: modules[name].weight for name in self.scales}
        self.keep_alive = []
        self.quantized = []

    def __call__(self, network) -> None:
        import tensorrt as trt

        for index in range(network.num_layers):
            layer = network.get_layer(index)
            match = _NODE.search(layer.name)
            if layer.type != trt.LayerType.MATRIX_MULTIPLY or not match:
                continue
            name = f"transformer_blocks.{match.group(1)}.{match.group(2).replace('/', '.')}"
            if name in self.scales:
                layer.__class__ = trt.IMatrixMultiplyLayer
                self._quantize(network, layer, name)
        missing = sorted(set(self.scales) - set(self.quantized))
        if missing:
            raise RuntimeError(
                f"cogview3_plus FP8 found no denoiser product for {len(missing)} projections "
                f"(first: {missing[:3]})"
            )

    def _quantize(self, network, layer, name: str) -> None:
        import tensorrt as trt

        activation = layer.get_input(0)
        if activation.dtype != trt.bfloat16:
            raise ValueError(f"cogview3_plus FP8 needs bf16 activations, got {activation.dtype}")
        weight = self.weights[name].detach().float().cpu().numpy()
        out_features, in_features = weight.shape
        rank = len(layer.get_input(1).shape)
        # Linear exports as activation @ weight.T; keep the checkpoint layout and transpose
        # inside the product instead.
        if tuple(layer.get_input(1).shape)[-2:] != (in_features, out_features):
            raise ValueError(f"unexpected weight layout of {name} in the exported denoiser")
        packed, weight_scale = quantize_fp8_weight(weight)
        self.keep_alive.append(packed)
        shape = (1,) * (rank - 2) + (out_features, in_features)
        w = network.add_constant(
            shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = network.add_dequantize(w, self._scale(network, weight_scale), trt.bfloat16)
        scale = self._scale(network, self.scales[name])
        a = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(a, scale, trt.bfloat16)
        layer.set_input(0, a.get_output(0))
        layer.set_input(1, w.get_output(0))
        layer.op1 = trt.MatrixOperation.TRANSPOSE
        self.quantized.append(name)

    def _scale(self, network, value: float):
        import tensorrt as trt

        data = np.asarray([value], dtype=ml_dtypes.bfloat16)
        self.keep_alive.append(data)
        return network.add_constant(
            (1,), trt.Weights(trt.bfloat16, data.ctypes.data, 1)
        ).get_output(0)
