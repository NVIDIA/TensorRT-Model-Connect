# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""wav2vec2-owned FP8 TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) is self-quantization of the original checkpoint, because
no ModelOpt FP8 checkpoint exists for wav2vec2. It is built on the fp16 graph
(``precision="fp16"``); the fp32 graph is refused. Weights are quantized at build time,
one projection at a time: ``scale = max(abs(weight)) / 448`` (448 is the largest finite
e4m3 value), and the FP8 bytes are fed to the engine as a constant. The activation scale
of each projection input needs real audio, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (``max(abs(input)) / 448`` over LibriSpeech validation clips,
recorded with forward pre-hooks on the Transformers fp32 model) and is read from
``fp8_activation_scales.json``. Users do not run calibration. A projection with no entry
in that file stays unquantized, and so does a projection whose input scale is more than
``OUTLIER_FACTOR`` times the median scale of the checkpoint (an outlier input that FP8
would clip or resolve poorly); the committed base-960h table has none (largest 12.5x).
Each quantized projection becomes ``activation -> Quantize -> Dequantize -> MatMul``
with ``FP8 weight -> Dequantize`` on the other input.

Quantized projections (short names, ``N`` is the layer index): ``layer.N.q``, ``k``, ``v``,
``o`` (the attention output), ``fc1`` (``intermediate_dense``) and ``fc2`` (``output_dense``)
of every layer. The attention is decomposed, so its output projection is quantized as
well. The feature-encoder convolutions, the feature projection, the positional convolution,
the layer norms and the CTC head stay at the build precision: only the transformer GEMMs run
in FP8. Both Dequantize layers output the type of the activation they meet (fp16 in an fp16
build), so the GEMM writes that type directly. Weights keep the checkpoint's
``[out_features, in_features]`` layout, so the matmul transposes the weight operand.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# A projection whose input scale exceeds this many times the median scale stays unquantized.
OUTLIER_FACTOR = 20.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"

_SUPPORTED = ("fp8",)
_STEMS = ("q", "k", "v", "o", "fc1", "fc2")
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
# Checkpoint tensor (inside ``wav2vec2.encoder.layers.N``) of each short name.
HF_SUFFIX = {
    "q": "attention.q_proj",
    "k": "attention.k_proj",
    "v": "attention.v_proj",
    "o": "attention.out_proj",
    "fc1": "feed_forward.intermediate_dense",
    "fc2": "feed_forward.output_dense",
}


@dataclass(frozen=True)
class Wav2Vec2QuantContext:
    """Routes the quantized projections through Q/DQ; others stay unquantized."""

    scales: dict[str, float]  # short name -> activation scale
    graph: Any
    keep_alive: list = None  # type: ignore[assignment]

    @property
    def has_fp8_weights(self) -> bool:
        """True when any projection is FP8 (selects the FP8 build options)."""
        return bool(self.scales)

    def __post_init__(self):
        """Create the list that keeps weight buffers alive during the build."""
        if self.keep_alive is None:
            object.__setattr__(self, "keep_alive", [])

    def should_quantize(self, name: str) -> bool:
        """True when ``name`` (for example ``layer.3.fc1``) is a quantized projection."""
        return name in self.scales

    def linear(self, network, inp, name: str, weight, bias):
        """``inp @ weight.T + bias``; FP8 for quantized projections, the plain linear otherwise."""
        input_scale = self.scales.get(name)
        if input_scale is None:
            return self.graph.add_linear(network, inp, weight, bias)
        packed, weight_scale = quantize_fp8_weight(np.asarray(weight, dtype=np.float32))
        out = _wrap_fp8_matmul(
            network,
            inp,
            packed,
            weight_scale,
            input_scale,
            graph=self.graph,
            keep_alive=self.keep_alive,
        )
        if bias is None:
            return out
        bias = np.asarray(bias, dtype=np.float32)
        rank = len(inp.shape)
        constant = self.graph.add_constant(
            network, (1,) * (rank - 1) + (bias.shape[0],), bias, self.graph.numpy_dtype(inp)
        )
        return self.graph.add_sum(network, out, constant)


def _scale_const(network, graph, value: float):
    """One-element fp32 constant holding a Q/DQ scale."""
    return graph.add_constant(
        network, (1,), np.asarray([value], dtype=np.float32), dtype=np.float32
    )


def _wrap_fp8_matmul(
    network,
    activation,
    packed: np.ndarray,
    weight_scale: float,
    input_scale: float,
    *,
    graph,
    keep_alive,
):
    """Add ``activation @ weight.T`` with an FP8 weight and a static FP8 activation scale.

    Both Dequantize layers output the activation's type, so the matmul and its output
    stay in that type. With fp16 outputs, TensorRT's FP8 GEMM applies the two scales to
    an fp16 result, which overflows once an output exceeds about
    ``65504 * input_scale * weight_scale``; no wav2vec2 output reaches that (no
    non-finite logit on LibriSpeech, loud, clipped, silent and noise inputs; see the
    README).
    """
    dq_type = _dequantize_type(activation)
    n, k = packed.shape
    rank = len(tuple(activation.shape))

    # trt.Weights holds a raw pointer, so the buffer must outlive the build.
    keep_alive.append(packed)
    w_fp8 = trt.Weights(trt.DataType.FP8, packed.ctypes.data, n * k)
    w_const = network.add_constant((1,) * (rank - 2) + (n, k), w_fp8).get_output(0)
    w_dequant = network.add_dequantize(
        w_const, _scale_const(network, graph, weight_scale), dq_type
    )

    act_scale = _scale_const(network, graph, input_scale)
    a_quant = network.add_quantize(activation, act_scale, trt.DataType.FP8)
    a_dequant = network.add_dequantize(a_quant.get_output(0), act_scale, dq_type)

    output = network.add_matrix_multiply(
        a_dequant.get_output(0),
        trt.MatrixOperation.NONE,
        w_dequant.get_output(0),
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    if output.dtype == activation.dtype:
        return output
    return network.add_cast(output, activation.dtype).get_output(0)


def _dequantize_type(activation):
    """Dequantize output type: the activation's own type (fp16 or fp32)."""
    return activation.dtype


def configure_quantized_build(trt_config, quant_ctx) -> None:
    """Apply the FP8 build options and keep layer names for kernel inspection."""
    if quant_ctx is None:
        return
    trt_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if quant_ctx.has_fp8_weights and _DUAL_GEMM_KNOB in getattr(trt_config, "all_build_routes", ""):
        # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
        # The route is set only when this TensorRT build lists the knob.
        trt_config.build_route = f"-{_DUAL_GEMM_KNOB}=off"


def scale_key(cfg: dict, weights) -> str:
    """Key of this checkpoint's entry in the activation-scale file.

    Checkpoints of one geometry (the 100h and 960h base models) share every shape but not
    the weights, so the first CTC head biases is part of the key.
    """
    head = np.asarray(weights["lm_head.bias"], dtype=np.float32).reshape(-1)[:3]
    fingerprint = "_".join(f"{value:+.4f}" for value in head)
    return (
        f"wav2vec2-h{int(cfg['hidden_size'])}-l{int(cfg['num_hidden_layers'])}"
        f"-v{int(cfg['vocab_size'])}-{fingerprint}"
    )


def projection_names(cfg: dict) -> list[str]:
    """Short names of every quantizable projection of this model."""
    return [
        f"layer.{layer}.{stem}" for layer in range(int(cfg["num_hidden_layers"])) for stem in _STEMS
    ]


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


def load_activation_scales(key: str) -> dict[str, float]:
    """Return the committed activation scales for this checkpoint, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"wav2vec2 FP8 build requires {path}, which was not found") from error
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this checkpoint."
        )
    return table[key]


def keep_unquantized(activation_scales: dict[str, float]) -> set[str]:
    """Projections whose input scale is above ``OUTLIER_FACTOR`` x the median scale."""
    if not activation_scales:
        return set()
    median = statistics.median(float(value) for value in activation_scales.values())
    return {
        name for name, value in activation_scales.items()
        if float(value) > OUTLIER_FACTOR * median
    }


def calibrate_wav2vec2(weights, cfg: dict, graph, quantization: str) -> Wav2Vec2QuantContext:
    """Pair the stored activation scales with the loaded projections of this checkpoint."""
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"wav2vec2 supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    activation_scales = load_activation_scales(scale_key(cfg, weights))
    kept = keep_unquantized(activation_scales)
    scales: dict[str, float] = {}
    for name in projection_names(cfg):
        input_scale = activation_scales.get(name)
        if input_scale is None or name in kept:
            continue
        layer, stem = name.split(".")[1], name.split(".")[2]
        key = f"wav2vec2.encoder.layers.{layer}.{HF_SUFFIX[stem]}.weight"
        if key not in weights:
            raise ValueError(f"checkpoint has no {key}")
        if f"{key[: -len('.weight')]}.weight_scale" in weights:
            raise ValueError(
                f"{key} is already quantized; fp8 self-quantization needs the original checkpoint"
            )
        scales[name] = float(input_scale)
    if not scales:
        raise RuntimeError("wav2vec2 FP8 self-quantization matched no projection in the checkpoint")
    return Wav2Vec2QuantContext(scales=scales, graph=graph)
