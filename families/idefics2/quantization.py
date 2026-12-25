# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 and NVFP4 self-quantization of the Idefics2 Mistral decoder.

No ModelOpt FP8 or NVFP4 checkpoint of Idefics2 exists, so ``quantization="fp8"``
and ``quantization="nvfp4"`` quantize the original checkpoint while the text
engine is built, one projection at a time. Quantized weights are never stored.

Recipe: the q, k, v, o, gate, up and down projections of every decoder layer
(``PROJECTIONS``). The SigLIP tower, the connector (modality projection and
perceiver resampler), the token embedding, the language-model head and the
norms keep the build precision. A projection whose calibrated scale is ``null``
(an input more than 20 times the median of its kind) stays unquantized.

FP8 (W8A8, per-tensor scales): weight scale ``max(amax(W) / 448, 2**-24)``; the
activation scale is static, ``amax / 448`` of the projection input, calibrated
once offline with ModelOpt ``FP8_DEFAULT_CFG`` (max) by ``calibrate_scales.py``
and read from ``fp8_activation_scales.json``. Each projection becomes::

    activation -> Quantize -> Dequantize -> MatMul (build-type output)
    FP8 weight -> Dequantize ----------------^

NVFP4 (Blackwell): the projections in ``NVFP4_PROJECTIONS`` are W4A4 NVFP4, the
others keep the FP8 recipe. The weight is the ModelOpt NVFP4 format
(``weight_scale_2 = amax * fp32(1 / 2688)``, one e4m3 block scale per 16 inputs,
E2M1 values packed two per byte, first value in the low nibble); the activation
is quantized at run time by ``add_dynamic_quantize`` with the static global
scale ``amax / 2688`` (the same calibrated amax as FP8, so one file serves both).
Users do not run calibration; a checkpoint without scales raises.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
E2M1_MAX = 6.0
NVFP4_BLOCK_SIZE = 16
NVFP4_MAX = E2M1_MAX * FP8_E4M3_MAX
# Smallest FP8 weight scale: an all-zero or near-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8", "nvfp4")
IDENTITY_VALUES = 8
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
# Hugging Face stem under ``model.text_model.layers.N.`` -> scale-file stem.
PROJECTIONS = (
    ("self_attn.q_proj", "w_q"),
    ("self_attn.k_proj", "w_k"),
    ("self_attn.v_proj", "w_v"),
    ("self_attn.o_proj", "w_o"),
    ("mlp.gate_proj", "w_gate"),
    ("mlp.up_proj", "w_up"),
    ("mlp.down_proj", "w_down"),
)
STEMS = dict(PROJECTIONS)
# Scale-file stems that are NVFP4 under quantization="nvfp4"; the others stay FP8.
NVFP4_PROJECTIONS = ("w_q", "w_k", "w_v", "w_o", "w_gate", "w_up", "w_down")
_NAME = re.compile(
    r"^model\.text_model\.layers\.(\d+)\.(" + "|".join(re.escape(h) for h, _ in PROJECTIONS) + ")$"
)


def projection_name(module_name: str) -> str | None:
    """``layer.N.<stem>`` of a decoder projection module name, else None."""
    match = _NAME.match(module_name)
    if match is None:
        return None
    return f"layer.{match.group(1)}.{STEMS[match.group(2)]}"


def scale_key(config) -> str:
    """Key of one decoder config in the activation-scale file."""
    text = config["text_config"]
    return (
        f"idefics2-h{text['hidden_size']}-l{text['num_hidden_layers']}-i{text['intermediate_size']}"
    )


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(config, norm) -> dict[str, float | None]:
    """The committed FP8 activation scales of this checkpoint, or raise.

    Fine-tunes share the decoder config but not the activation ranges, so an
    entry also stores the first values of the final norm weight of the
    calibrated checkpoint, and another checkpoint is refused.
    """
    table = json.loads((Path(__file__).parent / ACTIVATION_SCALES_FILENAME).read_text("utf-8"))
    key = scale_key(config)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"Idefics2 has no calibrated activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax):
        raise ValueError("Idefics2 weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(weight / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


_E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Midpoints between neighbouring E2M1 values; a value on a midpoint goes to the even code.
_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_MIDPOINT_ROUNDS_UP = (False, True, False, True, False, True, False)


def _e2m1_codes(scaled: np.ndarray) -> np.ndarray:
    """Sign-magnitude E2M1 codes (0..15) of already block-scaled values."""
    magnitude = np.abs(scaled)
    code = np.zeros(scaled.shape, dtype=np.uint8)
    for midpoint, up in zip(_MIDPOINTS, _MIDPOINT_ROUNDS_UP, strict=True):
        code += (magnitude >= midpoint if up else magnitude > midpoint).astype(np.uint8)
    return code | ((scaled < 0).astype(np.uint8) << 3)


def quantize_nvfp4_weight(weight) -> tuple[np.ndarray, np.ndarray, float]:
    """Packed E2M1 bytes ``[out, in / 2]``, e4m3 block scales ``[out, in / 16]`` and
    ``weight_scale_2`` of ``weight`` ``[out, in]`` (the ModelOpt NVFP4 weight format)."""
    weight = np.asarray(weight, dtype=np.float32)
    rows, columns = weight.shape
    if columns % NVFP4_BLOCK_SIZE:
        raise ValueError(f"Idefics2 NVFP4 needs inputs in blocks of 16, got {columns}")
    amax = np.float32(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("Idefics2 weight has no finite positive amax for NVFP4")
    # ModelOpt multiplies by fp32(1 / 2688); the same operation gives the same bytes.
    weight_scale_2 = np.float32(amax * np.float32(1.0 / NVFP4_MAX))
    blocks = weight.reshape(rows, columns // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
    block_amax = np.abs(blocks).max(axis=-1)
    scale = np.minimum(block_amax / np.float32(E2M1_MAX) / weight_scale_2, np.float32(448))
    scale = scale.astype(ml_dtypes.float8_e4m3fn).astype(np.float32)
    scale = np.where(scale == 0, np.float32(1.0), scale).astype(np.float32)
    code = _e2m1_codes(blocks / (scale[..., None] * weight_scale_2)).reshape(rows, columns)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).astype(np.uint8)
    block_scale = scale.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), np.ascontiguousarray(block_scale), float(weight_scale_2)


@dataclass
class QuantContext:
    """Static activation scale (``amax / 448``) of each quantized projection
    (``layer.N.w_q``) and the projections that are NVFP4."""

    input_scales: dict[str, float]
    nvfp4: frozenset = frozenset()
    keep_alive: list = field(default_factory=list)

    def configure(self, options) -> None:
        """Keep per-layer names in the plan; FP8 gate/up turn the fused gate/up kernel off.

        TensorRT 11.1 fails to compile the fused gate/up (dual GEMM) kernel whose
        output feeds an FP8 Quantize in other families. The route is set only
        when this TensorRT build lists the knob.
        """
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        fp8_mlp = any(
            name.endswith((".w_gate", ".w_up")) and name not in self.nvfp4
            for name in self.input_scales
        )
        if fp8_mlp and _DUAL_GEMM_KNOB in getattr(options, "all_build_routes", ""):
            options.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def quantized(self, module_name) -> bool:
        return projection_name(module_name) in self.input_scales

    def _scalar(self, net, value, dtype):
        array = np.asarray([value], dtype=np.float16 if dtype == trt.float16 else np.float32)
        self.keep_alive.append(array)
        out = net.add_constant((1,), array).get_output(0)
        if dtype not in (trt.float16, trt.float32):
            out = net.add_cast(out, dtype).get_output(0)
        return out

    def project(self, net, x, weight, module_name):
        """``x @ weight.T`` with a quantized weight; the output has the type of ``x``."""
        name = projection_name(module_name)
        if name in self.nvfp4:
            return self._nvfp4(net, x, weight, name)
        input_scale = self.input_scales[name]
        packed, weight_scale = quantize_fp8_weight(weight)
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        dtype = x.dtype
        shape = (1,) * (len(x.shape) - 2) + packed.shape
        constant = net.add_constant(
            shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = net.add_dequantize(constant, self._scalar(net, weight_scale, dtype), dtype)
        a_scale = self._scalar(net, input_scale, dtype)
        q = net.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = net.add_dequantize(q, a_scale, dtype).get_output(0)
        return net.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w.get_output(0), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)

    def _nvfp4(self, net, x, weight, name):
        dtype = x.dtype
        packed, block_scale, weight_scale_2 = quantize_nvfp4_weight(weight)
        self.keep_alive += [packed, block_scale]
        rows, columns = np.asarray(weight).shape
        shape = tuple(int(v) for v in x.shape)
        tokens = int(np.prod(shape[:-1]))
        w = net.add_constant(
            (rows, columns), trt.Weights(trt.DataType.FP4, packed.ctypes.data, rows * columns)
        ).get_output(0)
        scales = net.add_constant(
            (rows, columns // NVFP4_BLOCK_SIZE),
            trt.Weights(trt.DataType.FP8, block_scale.ctypes.data, block_scale.size),
        ).get_output(0)
        w_scale = net.add_dequantize(scales, self._scalar(net, weight_scale_2, trt.float32), dtype)
        w = net.add_dequantize(w, w_scale.get_output(0), dtype)
        w.axis = 1
        flat = net.add_shuffle(x)
        flat.reshape_dims = (tokens, columns)
        global_scale = self._scalar(
            net, self.input_scales[name] * FP8_E4M3_MAX / NVFP4_MAX, trt.float32
        )
        dynamic = net.add_dynamic_quantize(
            flat.get_output(0), 1, NVFP4_BLOCK_SIZE, trt.DataType.FP4, trt.DataType.FP8
        )
        dynamic.set_input(1, global_scale)
        a_scale = net.add_dequantize(dynamic.get_output(1), global_scale, dtype)
        a = net.add_dequantize(dynamic.get_output(0), a_scale.get_output(0), dtype)
        a.axis = 1
        y = net.add_matrix_multiply(
            a.get_output(0),
            trt.MatrixOperation.NONE,
            w.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        unflat = net.add_shuffle(y)
        unflat.reshape_dims = (*shape[:-1], rows)
        return unflat.get_output(0)


def decoder_quantization(config, norm, quantization: str, scales=None) -> QuantContext:
    """The recipe for this checkpoint: one activation scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"Idefics2 quantization must be none, fp8 or nvfp4, not {quantization!r}")
    if scales is None:
        scales = load_activation_scales(config, norm)
    input_scales = {}
    for layer in range(config["text_config"]["num_hidden_layers"]):
        for _, stem in PROJECTIONS:
            name = f"layer.{layer}.{stem}"
            if name not in scales:
                raise ValueError(f"Idefics2 activation scale file has no entry for {name}")
            scale = scales[name]
            if scale is None:
                continue
            if isinstance(scale, bool) or not (
                isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
            ):
                raise ValueError(f"Idefics2 activation scale of {name} must be finite and positive")
            input_scales[name] = float(scale)
    nvfp4 = frozenset(
        name
        for name in input_scales
        if quantization == "nvfp4" and name.rsplit(".", 1)[1] in NVFP4_PROJECTIONS
    )
    return QuantContext(input_scales, nvfp4)
