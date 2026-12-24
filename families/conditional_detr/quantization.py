# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""conditional_detr-owned FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time, because no
FP8 checkpoint of Conditional DETR exists. Weights are quantized one projection at a time:
``scale = max(abs(weight)) / 448`` (448 is the largest finite e4m3 value), and the FP8 bytes
are fed to the engine as a constant. FP8 weights are never stored. The activation scale of
each projection input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (max calibration on COCO validation images) and is read from
``fp8_activation_scales.json``. Users do not run calibration.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul
    FP8 weight -> Dequantize(fp16) -----------------^

Both Dequantize layers output fp16, so the FP8 GEMM writes fp16 and the bias add fuses
into its epilogue. The NaN scan on COCO images found no overflow.

The recipe (``RECIPE_PARTS``) is the two feed-forward linears (``fc1``, ``fc2``) of every
encoder layer. The decoder always runs in float32 (see the README), so it has no FP8 path.
The other encoder linears and the ResNet-50 convolutions lose detections in FP8 and stay
in fp16 (see the README). A projection whose scale entry is ``null`` stays in fp16 on
purpose (a calibrated input above 20 times the median of its kind, or an all-zero input); a
projection missing from the file is an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
OUTLIER_RATIO = 20.0
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14
_SUPPORTED = ("fp8",)
PARTS = ("encoder_mlp",)
RECIPE_PARTS = PARTS


@dataclass(frozen=True)
class FP8Weight:
    """One projection weight stored as raw fp8_e4m3 bytes with one per-tensor scale."""

    packed: np.ndarray  # [in_features, out_features] raw fp8_e4m3 bytes
    weight_scale: float


@dataclass
class QuantContext:
    """Routes the quantized projections through Q/DQ; the others stay unquantized."""

    input_scales: dict[str, float]
    weights: dict[str, FP8Weight]
    keep_alive: list = field(default_factory=list)
    # Quantize/Dequantize results by (activation, scale), so projections that read the
    # same tensor with the same scale share one pair.
    _shared: dict = field(default_factory=dict)

    def should_quantize(self, module: str) -> bool:
        """True when ``module`` (for example ``model.encoder.layers.3.fc1``) is an FP8 GEMM."""
        return module in self.weights

    def _scale(self, network, value: float):
        import tensorrt as trt

        data = np.asarray([value], dtype=np.float16)
        self.keep_alive.append(data)
        return network.add_constant((1,), trt.Weights(data)).get_output(0)

    def quantize_input(self, network, activation, module: str):
        """``activation -> Quantize -> Dequantize(fp16)`` with the input scale of ``module``."""
        import tensorrt as trt

        if activation.dtype != trt.float16:
            raise ValueError(
                f"conditional_detr FP8 needs an fp16 activation, got {activation.dtype}"
            )
        scale = self.input_scales[module]
        key = (id(activation), scale)
        if key not in self._shared:
            constant = self._scale(network, scale)
            quantized = network.add_quantize(activation, constant, trt.DataType.FP8)
            dequantized = network.add_dequantize(quantized.get_output(0), constant, trt.float16)
            # Keep the activation alive so its id cannot be reused by another tensor.
            self._shared[key] = (activation, dequantized.get_output(0))
        return self._shared[key][1]

    def matmul(self, network, dequantized_activation, module: str):
        """``activation @ weight`` of ``module`` with its FP8 weight constant."""
        import tensorrt as trt

        weight = self.weights[module]
        packed = weight.packed
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(packed)
        constant = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        dequantized = network.add_dequantize(
            constant, self._scale(network, weight.weight_scale), trt.float16
        ).get_output(0)
        return network.add_matrix_multiply(
            dequantized_activation, trt.MatrixOperation.NONE, dequantized, trt.MatrixOperation.NONE
        ).get_output(0)


def configure_fp8_build(builder_config, quant_ctx) -> None:
    """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
    import tensorrt as trt

    if quant_ctx is not None:
        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(config, weights) -> str:
    """Key of this checkpoint's entry in the activation-scale file.

    The key holds the model config values that change the activation ranges and, because
    checkpoints of the same model config differ in training, the sums of absolute values
    (5 significant digits) of the input projection and the first encoder ``fc1`` weights.
    """
    return (
        f"conditional_detr-d{config.hidden}-e{config.encoder_layers}-d{config.decoder_layers}"
        f"-fe{config.encoder_ffn}-fd{config.decoder_ffn}"
        f"-h{config.encoder_heads}x{config.decoder_heads}-q{config.num_queries}"
        f"-c{config.num_classes}"
        f"-w{_abs_sum(weights['model.input_projection.weight']):.4e}"
        f"-{_abs_sum(weights['model.encoder.layers.0.fc1.weight']):.4e}"
    )


def part_modules(config, part: str) -> list[str]:
    """Checkpoint module names (without ``.weight``) of the linears of one part."""
    if part != "encoder_mlp":
        raise ValueError(f"unknown conditional_detr part {part!r}; parts are {list(PARTS)}")
    layers = [f"model.encoder.layers.{index}" for index in range(config.encoder_layers)]
    return [f"{layer}.{name}" for layer in layers for name in ("fc1", "fc2")]


def projection_names(config, parts: tuple[str, ...] = PARTS) -> list[str]:
    """Names of every linear of the given parts."""
    return [name for part in parts for name in part_modules(config, part)]


def quantize_fp8_weight(weight: np.ndarray) -> FP8Weight:
    """Quantize one ``[out, in]`` weight to e4m3 with a single scale, stored ``[in, out]``."""
    matrix = np.asarray(weight, dtype=np.float32).T
    amax = float(np.abs(matrix).max()) if matrix.size else 0.0
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(matrix / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8))
    return FP8Weight(packed, scale)


def load_activation_scales(config, weights, path: Path | None = None) -> dict[str, float | None]:
    """The committed activation scales of this checkpoint, or raise when there are none."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME if path is None else path
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config, weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run python -m families.conditional_detr.calibrate_fp8_scales for this checkpoint."
        )
    return table[key]


def quant_context(config, weights, quantization: str, *, precision: str, scales=None):
    """Quantize the recipe projections of the loaded weights and pair them with their scales.

    ``scales`` replaces the committed table (tests). A recipe projection without an entry,
    or an entry for a projection this model config does not have, is an error.
    """
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"conditional_detr supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"conditional_detr FP8 needs precision fp16, got {precision!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights):
        raise ValueError("the checkpoint is already quantized; FP8 needs the original")
    table = load_activation_scales(config, weights) if scales is None else scales
    names = projection_names(config, RECIPE_PARTS)
    unexpected = sorted(set(table) - set(projection_names(config)))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has a scale for {unexpected[0]}, which this model "
            "config does not have; run calibrate_fp8_scales.py"
        )
    input_scales, packed = {}, {}
    for name in names:
        if name not in table:
            raise ValueError(f"{name} has no activation scale in {ACTIVATION_SCALES_FILENAME}")
        scale = table[name]
        if scale is None:
            continue  # left in fp16 on purpose by the calibration
        if not np.isfinite(scale) or scale < _FP16_MIN_NORMAL:
            raise ValueError(f"activation scale of {name} must be finite and at least 2**-14")
        weight = quantize_fp8_weight(weights[f"{name}.weight"])
        if weight.weight_scale < _FP16_MIN_NORMAL:
            raise ValueError(f"FP8 weight scale of {name} is below the smallest normal fp16")
        input_scales[name] = float(scale)
        packed[name] = weight
    if not packed:
        raise RuntimeError("conditional_detr FP8 matched no projection of the checkpoint")
    return QuantContext(input_scales, packed)
