# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""poolformer-owned FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time, because no
FP8 checkpoint exists for PoolFormer. Weights are quantized one convolution at a time:
``scale = max(abs(weight)) / 448`` (448 is the largest finite e4m3 value), and the FP8 bytes
are fed to the engine as a constant. FP8 weights are never stored. The activation scale of
each convolution input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max calibration, ImageNet
validation images) and is read from ``fp8_activation_scales.json``. Users do not run
calibration.

Each quantized convolution becomes::

    activation -> Quantize -> Dequantize(fp16) -> Convolution 1x1
    FP8 weight -> Dequantize(fp16) ------------------^

Both Dequantize layers output fp16, so the FP8 convolution writes fp16 and the bias add
fuses into its epilogue. No non-finite logit on 1,000 held-out ImageNet images.

Quantized (recipe: the dense convolutions of the CNN guidelines, restricted to the MLP):
``output.conv1`` and ``output.conv2`` of every block, the 1x1 convolutions that hold most
of the block weights and FLOPs. The patch embeddings, the pooling token mixer, the norms,
the layer scales and the classifier stay as in the fp16 engine. Quantizing patch
embeddings 1 to 3 as well made the plan 11% smaller again but did not make the engine
faster.

A convolution whose calibrated input scale is more than 20 times the median of the same
kind has a massive activation: its entry in the scale file is ``null`` and it stays in
fp16 on purpose. A convolution missing from the file is an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

from .config import Config

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14

_SUPPORTED = ("fp8",)
# Quantized convolutions of one block, named as in the checkpoint.
PROJECTIONS = ("output.conv1", "output.conv2")


@dataclass(frozen=True)
class _LayerScales:
    """Static activation scale and the FP8 kernel of one convolution."""

    input_scale: float
    packed: np.ndarray  # [out, in, k, k] raw fp8_e4m3 bytes
    weight_scale: float


def _scale_const(network, value: float, keep_alive: list):
    """One-element fp16 constant holding a Q/DQ scale (the Dequantize output type)."""
    data = np.asarray([value], dtype=np.float16)
    keep_alive.append(data)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass(frozen=True)
class PoolFormerQuantContext:
    """Routes the quantized convolutions through Q/DQ; others stay unquantized."""

    scales: dict[str, _LayerScales]
    # trt.Weights holds a raw pointer, so the buffers must outlive the build.
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, module: str) -> bool:
        """True when ``module`` (for example ``...block.0.0.output.conv1``) runs as FP8."""
        return module in self.scales

    def quantize_input(self, network, activation, module: str):
        """``activation -> Quantize -> Dequantize`` with the static per-tensor scale."""
        if activation.dtype != trt.float16:
            raise ValueError(f"poolformer FP8 needs an fp16 activation, got {activation.dtype}")
        scale = _scale_const(network, self.scales[module].input_scale, self.keep_alive)
        quant = network.add_quantize(activation, scale, trt.DataType.FP8)
        return network.add_dequantize(quant.get_output(0), scale, trt.float16).get_output(0)

    def kernel(self, network, module: str):
        """The FP8 kernel of ``module`` as ``FP8 constant -> Dequantize(fp16)``."""
        layer = self.scales[module]
        self.keep_alive.append(layer.packed)
        weights = trt.Weights(trt.DataType.FP8, layer.packed.ctypes.data, layer.packed.size)
        constant = network.add_constant(layer.packed.shape, weights).get_output(0)
        scale = _scale_const(network, layer.weight_scale, self.keep_alive)
        return network.add_dequantize(constant, scale, trt.float16).get_output(0)


def configure_fp8_build(builder_config, quant_ctx) -> None:
    """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
    if quant_ctx is None:
        return
    builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(weights, cfg: Config) -> str:
    """Key of this model's entry in the activation-scale file.

    The key holds the config values that change the activation ranges (widths, depths,
    input size) and, because checkpoints of the same architecture differ in training,
    the sum of absolute values (5 significant digits) of the first patch embedding and of
    the first block's ``output.conv1`` weight.
    """
    patch = weights["poolformer.encoder.patch_embeddings.0.projection.weight"]
    conv1 = weights["poolformer.encoder.block.0.0.output.conv1.weight"]
    return (
        f"poolformer-c{'x'.join(str(width) for width in cfg.hidden_sizes)}"
        f"-d{'x'.join(str(depth) for depth in cfg.depths)}-s{cfg.image_size}"
        f"-w{_abs_sum(patch):.4e}-{_abs_sum(conv1):.4e}"
    )


def quantize_fp8_weight(weight_fp32: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with a single scalar scale.

    Returns the raw fp8 bytes and ``scale = max(abs(weight)) / 448``; the same scale is
    the dequantize scale in the engine.
    """
    amax = float(np.abs(weight_fp32).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight_fp32 / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def projection_names(cfg: Config) -> list[str]:
    """Checkpoint module names of every quantized convolution."""
    return [
        f"poolformer.encoder.block.{stage}.{block}.{stem}"
        for stage, depth in enumerate(cfg.depths)
        for block in range(depth)
        for stem in PROJECTIONS
    ]


def load_activation_scales(weights, cfg: Config) -> dict[str, float | None]:
    """Return the committed activation scales for this model, or raise when none exist.

    An entry of ``None`` marks a convolution the calibration left unquantized on purpose.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"poolformer FP8 build requires {path}, which was not found") from error
    key = scale_key(weights, cfg)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this checkpoint."
        )
    return table[key]


def calibrate_poolformer(
    weights, cfg: Config, quantization: str, *, precision: str
) -> PoolFormerQuantContext:
    """Quantize the convolution weights one at a time and pair each with its stored scale.

    A convolution with no stored scale, or a stored scale for a convolution that is not
    quantized, is an error.
    """
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"poolformer supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"poolformer FP8 needs precision fp16, got {precision!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )
    activation_scales = load_activation_scales(weights, cfg)
    names = projection_names(cfg)
    unexpected = sorted(set(activation_scales) - set(names))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for convolutions that are not quantized, "
            f"for example {unexpected[0]}; run calibrate_fp8_scales.py for this checkpoint"
        )
    scales: dict[str, _LayerScales] = {}
    for name in names:
        if name not in activation_scales:
            raise ValueError(
                f"{name} has no activation scale in {ACTIVATION_SCALES_FILENAME}; "
                "run calibrate_fp8_scales.py"
            )
        input_scale = activation_scales[name]
        if input_scale is None:
            continue  # massive-activation convolution, left in fp16 by the calibration
        if not np.isfinite(input_scale) or input_scale <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
        packed, weight_scale = quantize_fp8_weight(
            np.asarray(weights[f"{name}.weight"], dtype=np.float32)
        )
        if min(input_scale, weight_scale) < _FP16_MIN_NORMAL:
            raise ValueError(f"FP8 scale of {name} is below the smallest normal fp16 value")
        scales[name] = _LayerScales(float(input_scale), packed, weight_scale)
    if not scales:
        raise RuntimeError("poolformer FP8 self-quantization matched no convolution")
    return PoolFormerQuantContext(scales=scales)
