# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data2Vec Vision FP8 TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) is self-quantization of the original checkpoint, because no
FP8 or NVFP4 Data2Vec Vision checkpoint exists. Weights are quantized at build time, one projection at
a time: ``scale = max(abs(weight)) / 448`` (448 is the largest finite e4m3 value), and the
FP8 bytes are fed to the engine as a constant. The activation scale of each projection
input needs real data, so it was calibrated once offline with ``calibrate_fp8_scales.py``
and is read from ``fp8_activation_scales.json``, keyed by the model config and a weight
fingerprint. Users do not run calibration. FP8 weights are never stored.

A checkpoint with no table, or a table that does not match the quantized projections, is
an error that names the calibration tool: there is no silent fallback.

Each quantized projection becomes ``activation -> Quantize -> Dequantize -> MatMul`` with
``FP8 weight -> Dequantize`` on the other input. The Dequantize layers and the matmul use
the type of the activation (fp16: FP8 builds use the fp16 graph only), so the matmul
output keeps that type and no cast is added.

Quantized projections of every encoder layer: ``query``, ``key``, ``value``, the attention
output (``attention.output.dense``), ``intermediate.dense`` and ``output.dense``. The
patch convolution, the embeddings, the layer norms, the attention matmuls, LayerScale and
the final layer norm stay in the work precision.
Weights keep the checkpoint's ``[out_features, in_features]`` layout, so the matmul
transposes the weight operand.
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
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
CALIBRATION_TOOL = "python -m families.data2vec_vision.calibrate_fp8_scales"
LAYER_PROJECTIONS = (
    "attention.attention.query",
    "attention.attention.key",
    "attention.attention.value",
    "attention.output.dense",
    "intermediate.dense",
    "output.dense",
)


@dataclass(frozen=True)
class _Projection:
    """One quantized projection: FP8 weight bytes, weight scale and activation scale."""

    packed: np.ndarray  # [out_features, in_features] raw fp8_e4m3 bytes
    weight_scale: float
    input_scale: float


@dataclass(frozen=True)
class Data2VecVisionQuantContext:
    """Routes the quantized projections through FP8 Q/DQ; the others stay unquantized."""

    projections: dict[str, _Projection]
    # trt.Weights holds a raw pointer, so the FP8 buffers must outlive the build.
    keep_alive: list = field(default_factory=list)

    def matmul_for(self, name):
        """The FP8 replacement of ``name``'s matrix product for ``graph.add_linear``, or None."""
        if name not in self.projections:
            return None
        return lambda network, source: self.matmul(network, source, name)

    def configure(self, settings) -> None:
        """Keep layer names for kernel inspection and turn off the dual-GEMM route."""
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(settings, "all_build_routes", ""):
            settings.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def matmul(self, network, source, name):
        """``source @ weight.T`` with an FP8 weight and a static FP8 input scale."""
        entry = self.projections[name]
        dtype = source.dtype
        if dtype != trt.float16:
            raise ValueError(f"Data2Vec Vision FP8 runs on the fp16 graph, got {dtype}")
        out_features, in_features = entry.packed.shape
        self.keep_alive.append(entry.packed)
        weight = trt.Weights(trt.DataType.FP8, entry.packed.ctypes.data, entry.packed.size)
        weight = network.add_constant((out_features, in_features), weight).get_output(0)
        weight = network.add_dequantize(weight, _scale(network, entry.weight_scale), dtype)
        input_scale = _scale(network, entry.input_scale)
        quantized = network.add_quantize(source, input_scale, trt.DataType.FP8).get_output(0)
        activation = network.add_dequantize(quantized, input_scale, dtype).get_output(0)
        return network.add_matrix_multiply(
            activation,
            trt.MatrixOperation.NONE,
            weight.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)


def _scale(network, value):
    """One-element fp16 constant holding a Q/DQ scale."""
    array = np.asarray([value], dtype=np.float16)
    return network.add_constant((1,), array).get_output(0)


def _abs_sum(values) -> float:
    return float(np.abs(np.asarray(values, dtype=np.float64)).sum())


def scale_key(cfg, weights: dict) -> str:
    """Key of this checkpoint's entry in the activation-scale file.

    The model config (width, layers, MLP width, patch and image size) plus two weight sums
    (sum of absolute values, 5 significant digits) of the class token and the layer-0
    query weight, because fine-tuned checkpoints share the model config with their base.
    """
    cls = weights["embeddings.cls_token"]
    query = weights["encoder.layer.0.attention.attention.query.weight"]
    return (
        f"data2vec_vision-h{cfg['hidden_size']}-l{cfg['num_hidden_layers']}"
        f"-i{cfg['intermediate_size']}-p{cfg['patch_size']}-s{cfg['image_size']}"
        f"-w{_abs_sum(cls):.4e}-{_abs_sum(query):.4e}"
    )


def projections(cfg) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantized projection."""
    return [
        f"encoder.layer.{layer}.{stem}"
        for layer in range(cfg["num_hidden_layers"])
        for stem in LAYER_PROJECTIONS
    ]


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and its per-tensor scale ``max(abs(weight)) / 448``."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def load_activation_scales(key: str) -> dict[str, float]:
    """The committed activation scales of this checkpoint; raise when there are none."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for model config {key!r}; available: "
            f"{sorted(table)}. Run `{CALIBRATION_TOOL} calibrate` for this checkpoint."
        )
    return table[key]


def check_not_quantized(model_dir: Path) -> None:
    """Refuse a checkpoint that is already quantized (self-quantization needs the original)."""
    model_dir = Path(model_dir)
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    if config.get("quantization_config") or (model_dir / "hf_quant_config.json").is_file():
        raise ValueError(
            f"{model_dir} is an already quantized checkpoint; data2vec_vision fp8 self-quantization needs "
            "the original checkpoint"
        )


def quantize(cfg, weights: dict, quantization: str) -> Data2VecVisionQuantContext:
    """Quantize the projections one at a time and pair them with the stored scales."""
    if quantization != "fp8":
        raise NotImplementedError(
            f"data2vec_vision supports quantization fp8 or none; got {quantization!r}"
        )
    key = scale_key(cfg, weights)
    scales = load_activation_scales(key)
    names = projections(cfg)
    missing = [name for name in names if name not in scales]
    unused = sorted(set(scales) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {key!r} does not match the model: "
            f"{len(missing)} projections without a scale (first: {missing[:3]}), "
            f"{len(unused)} scales without a projection (first: {unused[:3]}). "
            f"Re-run `{CALIBRATION_TOOL} calibrate` for this checkpoint."
        )
    result = {}
    for name in names:
        input_scale = scales[name]
        if type(input_scale) not in (int, float) or not np.isfinite(input_scale):
            raise ValueError(f"FP8 activation scale of {name!r} must be a finite number")
        if input_scale <= 0:
            raise ValueError(f"FP8 activation scale of {name!r} must be positive")
        packed, weight_scale = quantize_fp8_weight(weights[f"{name}.weight"])
        result[name] = _Projection(packed, weight_scale, float(input_scale))
    return Data2VecVisionQuantContext(projections=result)
