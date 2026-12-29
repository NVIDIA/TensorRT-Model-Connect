# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Splinter FP8 self-quantization of the original checkpoint at build time.

FP8 weights are never stored: no FP8 checkpoint of Splinter exists, so the float32
checkpoint is quantized while the engine is built (``--quantization fp8``).

Projections (recipe: every encoder linear, as in the public FP8 recipes of small text
encoders): query, key, value, the attention output dense, the intermediate dense and the
output dense of every layer. Attention is built from explicit matmuls and a softmax here, so
the attention output projection quantizes as well. The embeddings, the layer norms, GELU and
the attention products and softmax stay in the build precision (fp16).

W8A8: FP8 e4m3 weights with one per-tensor scale ``amax / 448``, computed from the
checkpoint weight on every build. The static per-tensor activation scale of each projection
input was calibrated once offline with ``calibrate_fp8_scales.py`` and is read from
``fp8_activation_scales.json``, keyed by the model config. A projection stored as ``null``
stays fp16; a missing entry is an error. Graph::

    activation (fp16) -> Quantize -> Dequantize(fp16) -> MatMul -> fp16 -> + bias
    FP8 weight ----------------------> Dequantize(fp16) --^
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
FORMATS = ("fp8",)
PROJECTIONS = (
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "attention.output.dense",
    "intermediate.dense",
    "output.dense",
)
_ENCODER_PREFIX = "encoder."


def module_names(num_layers: int) -> list[str]:
    """Scale-file names of every quantized projection of this model config."""
    return [f"layer.{layer}.{stem}" for layer in range(num_layers) for stem in PROJECTIONS]


def projection_name(module: str) -> str | None:
    """Scale-file name of a module path, or None when it is not quantized.

    ``encoder.layer.3.intermediate.dense`` and the Transformers module
    ``splinter.encoder.layer.3.intermediate.dense`` map to ``layer.3.intermediate.dense``.
    """
    module = module.removeprefix("splinter.")
    if not module.startswith(_ENCODER_PREFIX + "layer."):
        return None
    parts = module[len(_ENCODER_PREFIX) :].split(".", 2)
    if len(parts) != 3 or not parts[1].isdigit() or parts[2] not in PROJECTIONS:
        return None
    return f"layer.{parts[1]}.{parts[2]}"


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(cfg, weights) -> str:
    """Key of this model's entry in the activation-scale file.

    The model config values that change the activation ranges, plus two weight sums (sum of
    absolute values, 5 significant digits) so another checkpoint of the same model config
    gets another key: the embedding layer norm and the query weight of layer 0.
    """
    return (
        f"splinter-h{cfg['hidden_size']}-l{cfg['num_hidden_layers']}"
        f"-i{cfg['intermediate_size']}-n{cfg['num_attention_heads']}-v{cfg['vocab_size']}"
        f"-w{_abs_sum(weights['embeddings.LayerNorm.weight']):.4e}"
        f"-{_abs_sum(weights['encoder.layer.0.attention.self.query.weight']):.4e}"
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
            f"splinter has no calibrated FP8 activation scales for {key!r} (available: "
            f"{sorted(table)}); run families/splinter/calibrate_fp8_scales.py for this model"
        )
    return table[key]


def reject_quantized_checkpoint(model_dir) -> None:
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
class SplinterQuantContext:
    """FP8 weights and input scales of the quantized projections, keyed by module path."""

    projections: dict[str, _Projection]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, module: str) -> bool:
        return module in self.projections

    def matmul(self, module: str):
        """``(network, activation) -> activation @ weight.T`` through FP8 Q/DQ (no bias).

        Both Dequantize layers output the activation type, so the GEMM writes that type.
        """
        entry = self.projections[module]

        def run(network, activation):
            import tensorrt as trt

            if activation.dtype not in (trt.float16, trt.float32):
                raise ValueError(f"splinter FP8 needs a float activation, got {activation.dtype}")
            dtype = activation.dtype
            np_dtype = np.float16 if dtype == trt.float16 else np.float32

            def scale(value: float):
                data = np.asarray([value], dtype=np_dtype)
                self.keep_alive.append(data)
                return network.add_constant((1,), trt.Weights(data)).get_output(0)

            input_scale = scale(entry.input_scale)
            quantized = network.add_quantize(activation, input_scale, trt.DataType.FP8)
            dequantized = network.add_dequantize(quantized.get_output(0), input_scale, dtype)
            # trt.Weights keeps a raw pointer, so the bytes must outlive the build.
            self.keep_alive.append(entry.packed)
            rank = len(activation.shape)
            shape = (1,) * (rank - 2) + tuple(entry.packed.shape)
            weight = network.add_constant(
                shape, trt.Weights(trt.DataType.FP8, entry.packed.ctypes.data, entry.packed.size)
            ).get_output(0)
            weight = network.add_dequantize(weight, scale(entry.weight_scale), dtype)
            return network.add_matrix_multiply(
                dequantized.get_output(0),
                trt.MatrixOperation.NONE,
                weight.get_output(0),
                trt.MatrixOperation.TRANSPOSE,
            ).get_output(0)

        return run

    @staticmethod
    def configure_build(trt, builder_config) -> None:
        """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def quantize_splinter(cfg, weights, quantization: str, *, precision: str) -> SplinterQuantContext:
    """Quantize every projection that has a stored activation scale; raise on any mismatch."""
    if quantization not in FORMATS:
        raise NotImplementedError(
            f"splinter quantization must be one of {('none', *FORMATS)}, got {quantization!r}"
        )
    if precision != "fp16":
        raise NotImplementedError(f"splinter FP8 requires precision fp16, got {precision!r}")
    table = load_activation_scales(scale_key(cfg, weights))
    names = module_names(cfg["num_hidden_layers"])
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
        module = _ENCODER_PREFIX + name
        packed, weight_scale = quantize_fp8_weight(weights[f"{module}.weight"])
        projections[module] = _Projection(float(value), packed, weight_scale)
    if not projections:
        raise RuntimeError("splinter FP8 quantization matched no projection")
    return SplinterQuantContext(projections)
