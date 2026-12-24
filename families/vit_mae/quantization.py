# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ViT-MAE-owned FP8 TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) is self-quantization of the original checkpoint, because no
ModelOpt FP8 checkpoint exists for ViT-MAE. Weights are quantized at build time, one
projection at a time: ``scale = max(abs(weight)) / 448`` (448 is the largest finite e4m3
value), and the FP8 bytes are fed to the engine as a constant. FP8 weights are never stored.
The activation scale of each projection input needs real data, so it was calibrated once
offline with ``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max calibration over
masked ImageNet validation images) and is read from ``fp8_activation_scales.json``, one table
per checkpoint (model config plus a weight fingerprint). Users do not run calibration.

A checkpoint with no table, or a table that does not cover every projection, is an error
that names the calibration tool: there is no silent fallback. The one exception is an
outlier projection, whose scale is stored as ``null`` on purpose and which stays in fp16.

Recipe (the public ViT recipes of ModelOpt and TensorRT, as in the ``vit`` family): the
query, key and value projections, the attention output projection, ``intermediate.dense``
and ``output.dense`` of every encoder layer. Each one becomes ``activation -> Quantize ->
Dequantize -> MatMul`` with ``FP8 weight -> Dequantize`` on the other input; the Dequantize
layers and the GEMM run in fp16 (FP8 builds need the fp16 work type). The patch
convolution, the position table, the class token, the layer norms and the attention
matmuls are not quantized.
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
CALIBRATION_TOOL = "python -m families.vit_mae.calibrate_fp8_scales"
LAYER_PROJECTIONS = (
    "attention.attention.query",
    "attention.attention.key",
    "attention.attention.value",
    "attention.output.dense",
    "intermediate.dense",
    "output.dense",
)
_SUPPORTED = ("fp8",)


def quantize_fp8_weight(weight_fp32: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with a single scalar scale.

    Returns the raw fp8 bytes and ``scale = max(abs(weight)) / 448``; the same scale is the
    dequantize scale in the engine.
    """
    weight_fp32 = np.asarray(weight_fp32, dtype=np.float32)
    amax = float(np.abs(weight_fp32).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight_fp32 / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def _scale_const(network, value: float, keep_alive: list):
    """One-element fp16 constant holding a Q/DQ scale."""
    data = np.asarray([value], dtype=np.float16)
    keep_alive.append(data)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass
class VitMaeQuantContext:
    """Static activation scales per projection; weights are quantized while the graph is built."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, name: str) -> bool:
        """True when ``name`` (for example ``vit.encoder.layer.3.output.dense``) is quantized."""
        return name in self.input_scales

    def matmul(self, network, activation, name: str, weight: np.ndarray):
        """``activation @ weight.T`` with an FP8 weight and the static input scale of ``name``.

        ``weight`` is the checkpoint's ``[out_features, in_features]`` float32 tensor. With an
        fp16 Dequantize the FP8 GEMM keeps its accumulator in fp16 and applies the scales after,
        which overflows once an output exceeds about ``65504 * input_scale * weight_scale``; no
        output of the held-out images or the stress inputs reached it (see README).
        """
        if activation.dtype != trt.float16:
            raise ValueError(f"vit_mae FP8 needs fp16 activations, got {activation.dtype}")
        packed, weight_scale = quantize_fp8_weight(weight)
        out_features, in_features = packed.shape
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(packed)
        w_fp8 = trt.Weights(trt.DataType.FP8, packed.ctypes.data, out_features * in_features)
        w_const = network.add_constant((out_features, in_features), w_fp8).get_output(0)
        w_dequant = network.add_dequantize(
            w_const, _scale_const(network, weight_scale, self.keep_alive), trt.float16
        )
        act_scale = _scale_const(network, self.input_scales[name], self.keep_alive)
        a_quant = network.add_quantize(activation, act_scale, trt.DataType.FP8)
        a_dequant = network.add_dequantize(a_quant.get_output(0), act_scale, trt.float16)
        return network.add_matrix_multiply(
            a_dequant.get_output(0),
            trt.MatrixOperation.NONE,
            w_dequant.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)


def _abs_sum(values) -> float:
    return float(np.abs(np.asarray(values, dtype=np.float64)).sum())


def scale_key(config: dict, weights: dict) -> str:
    """Key of this checkpoint's table in the activation-scale file.

    Hidden size, layers, MLP size, patch size, image size and mask ratio change the
    activation ranges. ViT-MAE position tables are fixed sine-cosine tables, so the key also
    holds two weight sums of the checkpoint (sum of absolute values, 5 significant digits):
    the patch projection and the query weight of layer 0.
    """
    patch = weights["vit.embeddings.patch_embeddings.projection.weight"]
    query = weights["vit.encoder.layer.0.attention.attention.query.weight"]
    return (
        f"vit_mae-h{config['hidden_size']}-l{config['num_hidden_layers']}"
        f"-i{config['intermediate_size']}-p{config['patch_size']}-s{config['image_size']}"
        f"-m{config.get('mask_ratio', 0.75)}-w{_abs_sum(patch):.4e}-{_abs_sum(query):.4e}"
    )


def projections(config: dict) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantizable projection the graph uses."""
    return [
        f"vit.encoder.layer.{layer}.{stem}"
        for layer in range(config["num_hidden_layers"])
        for stem in LAYER_PROJECTIONS
    ]


def load_activation_scales(key: str) -> dict[str, float | None]:
    """Return the committed activation scales of this checkpoint, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"vit_mae FP8 build requires {path}, which was not found. "
            f"Run `{CALIBRATION_TOOL} calibrate` to create it."
        ) from error
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            f"Run `{CALIBRATION_TOOL} calibrate` for this checkpoint."
        )
    return table[key]


def check_not_quantized(model_dir: Path) -> None:
    """Refuse a checkpoint that is already quantized (self-quantization needs the original)."""
    model_dir = Path(model_dir)
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    if config.get("quantization_config") or (model_dir / "hf_quant_config.json").is_file():
        raise ValueError(
            f"{model_dir} is an already quantized checkpoint; vit_mae fp8 self-quantization "
            "needs the original checkpoint"
        )


def make_quant_context(weights: dict, config: dict, quantization: str) -> VitMaeQuantContext:
    """Check the stored scales against the model and the checkpoint; weights stay float32 here."""
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"vit_mae supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    key = scale_key(config, weights)
    activation_scales = load_activation_scales(key)
    names = projections(config)
    missing = [name for name in names if name not in activation_scales]
    unused = sorted(set(activation_scales) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {key!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            f"Re-run `{CALIBRATION_TOOL} calibrate` for this checkpoint."
        )
    scales: dict[str, float] = {}
    for name in names:
        value = activation_scales[name]
        if value is None:
            continue  # outlier projection, stays in fp16 on purpose
        value = float(value)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"FP8 activation scale of {name!r} must be finite and positive")
        if f"{name}.weight" not in weights:
            raise ValueError(f"vit_mae checkpoint has no {name}.weight")
        scales[name] = value
    if not scales:
        raise RuntimeError("vit_mae FP8 self-quantization matched no projection in the checkpoint")
    return VitMaeQuantContext(scales)
