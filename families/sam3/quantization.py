# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""sam3-owned FP8 self-quantization of the text encoder and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original ``facebook/sam3`` checkpoint at build
time, because no FP8 checkpoint exists. Weights are quantized one projection at a time:
``scale = max(abs(weight)) / 448`` (448 is the largest finite e4m3 value), and the FP8 bytes
are fed to the engine as a constant. FP8 weights are never stored. The activation scale of
each projection input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max calibration, text prompts) and
is read from ``fp8_activation_scales.json``. Users do not run calibration.

Each quantized projection becomes::

    activation -> (Cast to fp16) -> Quantize -> Dequantize(fp16) -> MatMul -> (Cast back)
    FP8 weight -> Dequantize(fp16) ------------------------------^

Both Dequantize layers output fp16, so the FP8 GEMM writes fp16. On the default ``fp16`` text
plan the activations are already fp16 and no cast is added. On the ``fp32`` text plan the FP8
projections run as fp16 islands (a cast in front, a cast behind), so the residual stream, layer
norms, activations and bias adds stay fp32. The risk of fp16 is an overflow above 65504 in a
projection output; the NaN scan on real and odd prompts found none.

Quantized (recipe: the attention and MLP linears of the CLIP text encoder, as in the public
text-encoder FP8 recipes): per block the fused query/key/value input (``self_attn.qkv``: q, k
and v read the same layer-norm output and share one input scale, each keeps its own weight
scale), the two MLP projections (``mlp.fc1``, ``mlp.fc2``) and, on the ``fp32`` text plan only,
the attention output projection (``self_attn.out_proj``). On the ``fp16`` text plan the Quantize
of ``self_attn.out_proj`` follows the fused attention directly, which TensorRT 11.4 cannot
compile (no implementation), so it stays fp16 there (``UNQUANTIZED_ON_FP16``); on the ``fp32``
plan the attention context reaches the Quantize through a cast and it compiles. Retest on every
newer TensorRT release. Token and position embeddings, layer norms, the attention matmuls and the
text projection stay in their default precision.

Not quantized, on purpose (measured, see the pull request): the vision image encoder (static
per-tensor FP8 on its 32 blocks gives a relative error of 0.11 on the deepest feature map
against 0.016 for the default plan and lowers the mask IoU against PyTorch from 0.9975 to 0.96,
for 10% lower plan time; its attention output projection also does not compile as FP8 on
TensorRT 11.4), the detector core engine (DETR encoder and decoder, geometry encoder, scoring,
mask head: width 256, about 470 small kernels, none above 0.14 ms) and the video tracker engines.

A projection whose calibrated input scale is more than 20 times the median of the same
projection in the other blocks has a massive activation: its entry in the scale file is
``null`` and it stays in its default precision on purpose. A projection missing from the file
is an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14

_SUPPORTED = ("fp8",)
# Quantized modules of one block. q, k and v read the same activation (the layer-norm output), so
# the three weights are one module with one input scale.
TEXT_PROJECTIONS = ("self_attn.qkv", "self_attn.out_proj", "mlp.fc1", "mlp.fc2")
_QKV = ("q_proj", "k_proj", "v_proj")
# Projections that stay fp16 on the fp16 text plan (no FP8 implementation after the fused
# attention on TensorRT 11.4).
UNQUANTIZED_ON_FP16: tuple[str, ...] = ("self_attn.out_proj",)


@dataclass(frozen=True)
class _FP8Weight:
    """One projection weight stored as raw fp8_e4m3 bytes with one per-tensor scale."""

    packed: np.ndarray  # [in_features, out_features] raw fp8_e4m3 bytes
    weight_scale: float
    in_features: int
    out_features: int


@dataclass(frozen=True)
class _LayerScales:
    """Static activation scale and the FP8 weights (q, k, v for ``qkv``) of one module."""

    input_scale: float
    weights: tuple[_FP8Weight, ...]


def _scale_const(network, value: float):
    """One-element fp16 constant holding a Q/DQ scale (the Dequantize output type)."""
    data = np.asarray([value], dtype=np.float16)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


def _quantize_dequantize(network, activation, input_scale: float):
    """``activation -> (Cast fp16) -> Quantize -> Dequantize`` with the static scale."""
    if activation.dtype != trt.float16:
        activation = network.add_cast(activation, trt.float16).get_output(0)
    act_scale = _scale_const(network, input_scale)
    quant = network.add_quantize(activation, act_scale, trt.DataType.FP8)
    return network.add_dequantize(quant.get_output(0), act_scale, trt.float16).get_output(0)


def _fp8_weight_matmul(network, dequantized_activation, weight: _FP8Weight, *, keep_alive: list):
    """Add ``activation @ weight`` for an FP8 weight constant with fp16 Dequantize."""
    rank = len(tuple(dequantized_activation.shape))
    shape = (1,) * max(0, rank - 2) + (weight.in_features, weight.out_features)
    # trt.Weights holds a raw pointer, so the buffer must outlive the build.
    keep_alive.append(weight.packed)
    w_fp8 = trt.Weights(
        trt.DataType.FP8, weight.packed.ctypes.data, weight.in_features * weight.out_features
    )
    w_const = network.add_constant(shape, w_fp8).get_output(0)
    w_dequant = network.add_dequantize(
        w_const, _scale_const(network, weight.weight_scale), trt.float16
    )
    return network.add_matrix_multiply(
        dequantized_activation,
        trt.MatrixOperation.NONE,
        w_dequant.get_output(0),
        trt.MatrixOperation.NONE,
    ).get_output(0)


@dataclass(frozen=True)
class Sam3QuantContext:
    """Routes the quantized projections through Q/DQ; others stay unquantized."""

    scales: dict[str, _LayerScales]
    keep_alive: list = None  # type: ignore[assignment]

    def __post_init__(self):
        """Create the list that keeps weight buffers alive during the build."""
        if self.keep_alive is None:
            object.__setattr__(self, "keep_alive", [])

    def should_quantize(self, module: str) -> bool:
        """True when ``module`` (for example ``text_model.encoder.layers.3.mlp.fc1``) runs as an FP8 GEMM."""
        return module in self.scales

    def quantize_input(self, network, activation, module: str):
        """The Quantize/Dequantize pair on the input of ``module`` (shared by q, k and v).

        An fp32 activation is cast to fp16 first, as the family's fp16 GEMM islands do.
        """
        return _quantize_dequantize(network, activation, self.scales[module].input_scale)

    def matmul(self, network, dequantized_activation, module: str, part: int = 0, out_dtype=None):
        """``activation @ weight`` for weight number ``part`` of ``module``.

        The result is cast to ``out_dtype`` (the activation dtype of the surrounding graph) when
        it differs from fp16.
        """
        out = _fp8_weight_matmul(
            network,
            dequantized_activation,
            self.scales[module].weights[part],
            keep_alive=self.keep_alive,
        )
        if out_dtype is not None and out_dtype != out.dtype:
            out = network.add_cast(out, out_dtype).get_output(0)
        return out


def configure_fp8_build(trt_config, quant_ctx) -> None:
    """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
    if quant_ctx is None:
        return
    trt_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(sam3_cfg: dict, text_weights) -> str:
    """Key of this model's entry in the activation-scale file.

    The key holds every config value that changes the text activation ranges (hidden size,
    layers, MLP size, heads, vocabulary, context length). Checkpoints of the same architecture
    differ in training, so the key also holds the numeric weight sums (sum of absolute values,
    5 significant digits) of the first block's q projection and first MLP projection.
    """
    return (
        f"sam3-text-h{sam3_cfg['text_hidden_size']}-l{sam3_cfg['text_num_layers']}"
        f"-i{sam3_cfg['text_intermediate_size']}-n{sam3_cfg['text_num_heads']}"
        f"-v{sam3_cfg['text_vocab_size']}-s{sam3_cfg['text_max_position_embeddings']}"
        f"-w{_abs_sum(text_weights['text_model.encoder.layers.0.self_attn.q_proj.weight']):.4e}"
        f"-{_abs_sum(text_weights['text_model.encoder.layers.0.mlp.fc1.weight']):.4e}"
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


def load_activation_scales(sam3_cfg: dict, text_weights) -> dict[str, float | None]:
    """Return the committed activation scales for this model config, or raise when none exist.

    An entry of ``None`` marks a projection the calibration left unquantized on purpose.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"sam3 FP8 build requires {path}, which was not found") from error
    key = scale_key(sam3_cfg, text_weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def text_module(layer: int, stem: str) -> str:
    """Name of a text block module in the scale file and in the quantization context."""
    return f"text_model.encoder.layers.{layer}.{stem}"


def projection_names(sam3_cfg: dict) -> list[str]:
    """Names of every quantizable projection module of this model config."""
    return [
        text_module(layer, stem)
        for layer in range(sam3_cfg["text_num_layers"])
        for stem in TEXT_PROJECTIONS
    ]


def _weight_names(module: str) -> list[str]:
    """Names of the ``[in, out]`` weights of a module (q, k, v for ``qkv``)."""
    if module.endswith(".qkv"):
        base = module[: -len("qkv")]
        return [f"{base}{part}.weight" for part in _QKV]
    return [f"{module}.weight"]


def calibrate_sam3(sam3_cfg: dict, text_weights, quantization: str, *, precision: str):
    """Quantize the loaded text weights (``[in, out]`` layout) one projection at a time.

    Pairs each with its stored activation scale. A projection with no stored scale, or a
    stored scale for a projection this model config does not quantize, is an error.
    """
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"sam3 supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    if precision not in ("fp16", "fp32"):
        raise ValueError(f"sam3 FP8 needs precision fp16 or fp32, got {precision!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in text_weights):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )
    activation_scales = load_activation_scales(sam3_cfg, text_weights)

    names = projection_names(sam3_cfg)
    unexpected = sorted(set(activation_scales) - set(names))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for projections that are not quantized, "
            f"for example {unexpected[0]}; run calibrate_fp8_scales.py for this model config"
        )
    scales: dict[str, _LayerScales] = {}
    for name in names:
        if name not in activation_scales:
            raise ValueError(
                f"{name} has no activation scale in {ACTIVATION_SCALES_FILENAME}; "
                "run calibrate_fp8_scales.py"
            )
        input_scale = activation_scales[name]
        if precision == "fp16" and name.endswith(UNQUANTIZED_ON_FP16):
            continue
        if input_scale is None:
            continue  # massive-activation projection, left unquantized by the calibration
        if not np.isfinite(input_scale) or input_scale <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
        packed_parts = []
        for key in _weight_names(name):
            if key not in text_weights:
                raise ValueError(f"checkpoint has no {key}")
            matrix = np.asarray(text_weights[key], dtype=np.float32)
            packed, weight_scale = quantize_fp8_weight(matrix)
            if min(input_scale, weight_scale) < _FP16_MIN_NORMAL:
                raise ValueError(f"FP8 scale of {name} is below the smallest normal fp16 value")
            packed_parts.append(_FP8Weight(packed, weight_scale, matrix.shape[0], matrix.shape[1]))
        scales[name] = _LayerScales(float(input_scale), tuple(packed_parts))
    if not scales:
        raise RuntimeError("sam3 FP8 self-quantization matched no projection in the checkpoint")
    return Sam3QuantContext(scales=scales)
