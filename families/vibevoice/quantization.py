# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the VibeVoice-1.5B language model and diffusion head.

No ModelOpt FP8 checkpoint of VibeVoice-1.5B exists, so ``quantization="fp8"``
quantizes the original BF16 checkpoint while the engines are built, one
projection at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales): the q, k, v, o, gate, up and down projections
of every language-model layer and the gate, up and down projections of every
diffusion-head layer. The q, k and v weights of a layer share one weight scale
(the largest of the three), as in the vibevoice_asr decoder. The acoustic and
semantic tokenizers, the connectors, the embedding, the language-model head, the
diffusion head's input, timestep, condition, modulation and output projections
and the norms keep BF16. A projection whose calibrated scale is ``null`` (an
input more than 20 times the median of its kind) stays BF16.

Weight scale ``max(amax / 448, 2**-24)``; the activation scale is static,
calibrated once offline (the ModelOpt ``FP8_DEFAULT_CFG`` max statistic) by
``calibrate_scales.py`` and read from ``fp8_activation_scales.json``. Users do not
run calibration; a checkpoint without scales raises. Each quantized projection
becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (bf16) [+ bias in bf16]
    FP8 weight -> Dequantize(bf16) -------------^

like the BF16 GEMMs and bias adds of the unquantized projections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero or near-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8",)
IDENTITY_VALUES = 8
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
# Checkpoint stem under ``model.language_model.layers.N.`` -> scale-file stem.
LM_PROJECTIONS = (
    ("self_attn.q_proj", "w_q"),
    ("self_attn.k_proj", "w_k"),
    ("self_attn.v_proj", "w_v"),
    ("self_attn.o_proj", "w_o"),
    ("mlp.gate_proj", "w_gate"),
    ("mlp.up_proj", "w_up"),
    ("mlp.down_proj", "w_down"),
)
# Checkpoint stem under ``model.prediction_head.layers.N.`` -> scale-file stem.
HEAD_PROJECTIONS = (
    ("ffn.gate_proj", "w_gate"),
    ("ffn.up_proj", "w_up"),
    ("ffn.down_proj", "w_down"),
)


def lm_name(layer: int, stem: str) -> str:
    """Scale-file name of a language-model projection (``lm.3.w_q``)."""
    return f"lm.{layer}.{stem}"


def head_name(layer: int, stem: str) -> str:
    """Scale-file name of a diffusion-head projection (``head.1.w_down``)."""
    return f"head.{layer}.{stem}"


def projection_names(cfg) -> list[str]:
    """Every projection the recipe quantizes, in scale-file naming."""
    names = [lm_name(layer, stem) for layer in range(cfg.num_layers) for _, stem in LM_PROJECTIONS]
    names += [
        head_name(layer, stem) for layer in range(cfg.head_layers) for _, stem in HEAD_PROJECTIONS
    ]
    return names


def scale_key(cfg) -> str:
    """Key of one model config (``VibeVoiceConfig``) in the activation-scale file."""
    return (
        f"vibevoice-h{cfg.hidden_size}-l{cfg.num_layers}-i{cfg.intermediate_size}"
        f"-hl{cfg.head_layers}-hi{cfg.head_intermediate_size}"
    )


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(cfg, norm, path: Path | None = None) -> dict[str, float | None]:
    """The committed FP8 activation scales of this checkpoint, or raise.

    Fine-tunes share the config but not the activation ranges, so an entry also
    stores the first values of the final norm weight of the calibrated
    checkpoint, and another checkpoint is refused.
    """
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(cfg)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"vibevoice has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    return entry["scales"]


def weight_amax(weight) -> float:
    """``max(abs(weight))`` in float32."""
    return float(np.abs(np.asarray(weight, dtype=np.float32)).max())


def quantize_fp8_weight(weight, amax: float | None = None) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale.

    ``amax`` (at least the weight's own) sets a scale shared with other weights.
    """
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(weight, dtype=np.float32))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    own = float(tensor.abs().max())
    if amax is None or not own <= amax:
        amax = own
    if not np.isfinite(amax):
        raise ValueError("vibevoice weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32)).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 activation scale of each quantized projection (``lm.N.w_q``)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, settings) -> None:
        """Keep per-layer names in the plan and turn the fused gate/up kernel off.

        TensorRT 11.1 fails to compile the fused gate/up (dual GEMM) kernel whose
        output feeds an FP8 Quantize in other families. The route is set only
        when this TensorRT build lists the knob.
        """
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(settings, "all_build_routes", ""):
            settings.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def quantized(self, name: str) -> bool:
        return name in self.input_scales

    def _scalar(self, network, value: float) -> trt.ITensor:
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), trt.Weights(array)).get_output(0)

    def linear(self, net, x, weight, bias, name: str, amax: float | None = None):
        """``x @ weight.T (+ bias)`` as an FP8 GEMM with a BF16 result, like ``Net.linear``.

        ``amax`` makes the weight scale ``amax / 448`` (a scale shared by several weights).
        """
        network = net.network
        rank = len(x.shape)
        weight = np.asarray(weight, dtype=np.float32)
        packed, weight_scale = quantize_fp8_weight(weight, amax)
        packed = packed.reshape((1,) * (rank - 2) + tuple(weight.shape))
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        constant = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = network.add_dequantize(constant, self._scalar(network, weight_scale), net.dtype)
        a_scale = self._scalar(network, self.input_scales[name])
        q = network.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(q, a_scale, net.dtype).get_output(0)
        product = network.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w.get_output(0), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias is None:
            return product
        return net.add(product, net.const(np.asarray(bias), (1,) * (rank - 1) + (weight.shape[0],)))


def model_quantization(cfg, norm, quantization: str, path: Path | None = None) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"vibevoice quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(cfg, norm, path)
    input_scales = {}
    for name in projection_names(cfg):
        if name not in scales:
            raise ValueError(f"vibevoice activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(f"vibevoice activation scale of {name} must be finite and positive")
        input_scales[name] = float(scale)
    return QuantContext(input_scales)
