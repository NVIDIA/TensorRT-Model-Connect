# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FSMT FP8 self-quantization of the original checkpoint at build time.

FP8 weights are never stored: no FP8 checkpoint of FSMT exists, so the float32 checkpoint is
quantized while the engines are built (``--quantization fp8``, on the fp16 graph).

Projections (recipe: the encoder and decoder linears of the public encoder-decoder FP8 recipes):
q, k, v and out projections of the encoder self-attention, of the decoder self-attention and
of the decoder cross-attention, and fc1 and fc2 of every layer. Attention is built from
explicit matmuls and a softmax, so the attention output projections quantize as well. The
shared embedding table and output projection, the position tables, the layer norms, ReLU and
the attention products and softmax keep the unquantized fp16 / fp32 graph.

W8A8: FP8 e4m3 weights with one per-tensor scale ``amax / 448``, computed from the checkpoint
weight on every build. The static per-tensor activation scale of each projection input was
calibrated once offline with ``calibrate_fp8_scales.py`` and is read from
``fp8_activation_scales.json``, keyed by the model config. A projection stored as ``null``
stays fp16; a missing entry is an error. Graph::

    activation (fp16) -> Quantize -> Dequantize(fp16) -> MatMul -> fp16 -> + bias
    FP8 weight ----------------------> Dequantize(fp16) --^

The Dequantize layers output fp16 (an fp32 Dequantize inside this fp16 graph gives wrong
results on TensorRT 11.5), so the FP8 GEMMs write fp16 like the unquantized fp16 GEMMs. The
engine inputs and outputs and the runtime are the same as in the unquantized bundle.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
FORMATS = ("fp8",)
_ATTENTION = ("q_proj", "k_proj", "v_proj", "out_proj")
ENCODER_PROJECTIONS = (*(f"self_attn.{name}" for name in _ATTENTION), "fc1", "fc2")
DECODER_PROJECTIONS = (
    *(f"self_attn.{name}" for name in _ATTENTION),
    *(f"encoder_attn.{name}" for name in _ATTENTION),
    "fc1",
    "fc2",
)
_MODULE = re.compile(r"^model\.(encoder|decoder)\.layers\.(\d+)\.([a-z0-9_]+(?:\.[a-z0-9_]+)?)$")


def module_names(config) -> list[str]:
    """Checkpoint module names of every quantized projection of this model config."""
    return [
        f"model.{side}.layers.{layer}.{stem}"
        for side, layers, stems in (
            ("encoder", config.encoder_layers, ENCODER_PROJECTIONS),
            ("decoder", config.decoder_layers, DECODER_PROJECTIONS),
        )
        for layer in range(layers)
        for stem in stems
    ]


def projection_name(module: str) -> str | None:
    """``module`` when it is a quantized projection (as a PyTorch module path), else None."""
    match = _MODULE.match(module)
    if match is None:
        return None
    stems = ENCODER_PROJECTIONS if match.group(1) == "encoder" else DECODER_PROJECTIONS
    return module if match.group(3) in stems else None


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(config, weights) -> str:
    """Key of this model's entry in the activation-scale file.

    The model config values that change the activation ranges, plus two weight sums (sum of
    absolute values, 5 significant digits) so another checkpoint of the same model config gets
    another key: the first encoder query weight and the first decoder fc1 weight.
    """
    return (
        f"fsmt-d{config.width}-e{config.encoder_layers}-d{config.decoder_layers}"
        f"-f{config.encoder_ffn}-v{config.source_vocab}"
        f"-w{_abs_sum(weights['model.encoder.layers.0.self_attn.q_proj.weight']):.4e}"
        f"-{_abs_sum(weights['model.decoder.layers.0.fc1.weight']):.4e}"
    )


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight / scale`` (``[out, in]`` layout) and ``scale = amax / 448``."""
    import ml_dtypes

    weight = np.asarray(weight, dtype=np.float32)
    if weight.ndim != 2 or not weight.size:
        raise ValueError("FP8 weight quantization expects a non-empty [out, in] matrix")
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def load_activation_scales(key: str) -> dict[str, float | None]:
    """The committed activation scales of ``key``; raise when this model was not calibrated."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"fsmt has no calibrated FP8 activation scales for {key!r} (available: "
            f"{sorted(table)}); run families/fsmt/calibrate_fp8_scales.py"
        )
    return table[key]


def reject_quantized_checkpoint(model_dir: Path) -> None:
    """Raise when the checkpoint is already quantized: FP8 self-quantization needs the original."""
    model_dir = Path(model_dir)
    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if raw.get("quantization_config") or (model_dir / "hf_quant_config.json").exists():
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )


@dataclass(frozen=True)
class _Projection:
    input_scale: float
    packed: np.ndarray  # [out, in] raw fp8_e4m3 bytes
    weight_scale: float


@dataclass
class FsmtQuantContext:
    """FP8 weights and input scales of the quantized projections, keyed by checkpoint module."""

    projections: dict[str, _Projection]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, module: str) -> bool:
        return module in self.projections

    def linear(self, trt, network, activation, module: str):
        """``activation @ weight.T`` through FP8 Q/DQ; returns the fp16 product (no bias)."""
        entry = self.projections[module]
        if activation.dtype != trt.float16:
            raise ValueError(f"FSMT FP8 needs an fp16 activation, got {activation.dtype}")

        def scale(value: float):
            data = np.asarray([value], dtype=np.float32)
            self.keep_alive.append(data)
            return network.add_constant((1,), trt.Weights(data)).get_output(0)

        input_scale = scale(entry.input_scale)
        quantized = network.add_quantize(activation, input_scale, trt.DataType.FP8)
        dequantized = network.add_dequantize(quantized.get_output(0), input_scale, trt.float16)
        # trt.Weights keeps a raw pointer, so the bytes must outlive the build.
        self.keep_alive.append(entry.packed)
        weight = network.add_constant(
            entry.packed.shape,
            trt.Weights(trt.DataType.FP8, entry.packed.ctypes.data, entry.packed.size),
        ).get_output(0)
        weight = network.add_dequantize(weight, scale(entry.weight_scale), trt.float16)
        return network.add_matrix_multiply(
            dequantized.get_output(0),
            trt.MatrixOperation.NONE,
            weight.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)

    @staticmethod
    def configure_build(trt, builder_config) -> None:
        """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def quantize_fsmt(config, weights, quantization: str) -> FsmtQuantContext:
    """Quantize every projection that has a stored activation scale; raise on any mismatch."""
    if quantization not in FORMATS:
        raise NotImplementedError(
            f"fsmt quantization must be one of {('none', *FORMATS)}, got {quantization!r}"
        )
    table = load_activation_scales(scale_key(config, weights))
    names = module_names(config)
    unexpected = sorted(set(table) - set(names))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has a scale for {unexpected[0]}, which this model "
            "does not have; run calibrate_fp8_scales.py for this model"
        )
    projections = {}
    for name in names:
        if name not in table:
            raise ValueError(
                f"{name} has no entry in {ACTIVATION_SCALES_FILENAME}; run calibrate_fp8_scales.py"
            )
        value = table[name]
        if value is None:
            continue  # massive activation, left fp16 on purpose by the calibration
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not (np.isfinite(value) and value > 0)
        ):
            raise ValueError(f"activation scale of {name} must be finite and positive")
        packed, weight_scale = quantize_fp8_weight(weights[f"{name}.weight"])
        projections[name] = _Projection(float(value), packed, weight_scale)
    if not projections:
        raise RuntimeError("fsmt FP8 quantization matched no projection")
    return FsmtQuantContext(projections)
