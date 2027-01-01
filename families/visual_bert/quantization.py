# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the VisualBERT encoder.

``quantization="fp8"`` quantizes the original checkpoint while the engine is built, because
no FP8 checkpoint of it exists. Every scale is computed at build time from the checkpoint;
no FP8 weight and no scale is stored in the repository or in a model file.

* Weight scale of each projection: ``max(abs(weight)) / 448`` (448 is the largest finite
  e4m3 value). The FP8 bytes are fed to the engine as constants.
* Input (activation) scale of each projection: ``max(abs(input)) / 448`` over a fixed
  calibration set that :func:`calibrate_input_amax` runs through an FP32 PyTorch copy of the
  encoder: seeded random token IDs and seeded synthetic region features (normal and
  rectified normal), short and long sequences. The engine's per-tensor scales are set by the
  layer-norm outlier channels and the GELU outputs of the checkpoint, which these inputs
  reach as well as real text does (measured: same quality as calibration on WikiText).

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul
    FP8 weight -> Dequantize(fp16) -----------------^

Quantized: per encoder layer ``attention.self.query``, ``attention.self.key``,
``attention.self.value`` (one shared Quantize with the largest of their input scales; each
keeps its own weight scale), ``intermediate.dense`` and ``output.dense``. The attention
output projection, the region projection, embeddings, layer norms, attention, GELU, the pooler
and both heads stay fp16.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
SUPPORTED = ("fp8",)
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14
ENCODER = "visual_bert.encoder.layer"
# Quantized projections of one encoder layer, as named below ``visual_bert.encoder.layer.N``.
PROJECTIONS = (
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "intermediate.dense",
    "output.dense",
)
# Calibration set: (sequences, text tokens, regions) for short and long requests.
_CALIBRATION_SHAPES = ((64, (8, 42), (1, 36)), (4, (300, 500), (100, 400)))
_CALIBRATION_SEED = 20261231
# [CLS], [SEP] and [MASK] of the bert-base-uncased WordPiece vocabulary that VisualBERT
# checkpoints use. Their rows carry the largest activations of the encoder, so calibration
# without them clips real requests.
_CLS, _SEP, _MASK = 101, 102, 103
_MASK_RATE = 0.15


def module_names(layers: int) -> list[str]:
    """Names of every quantized projection of this model config."""
    return [f"{ENCODER}.{layer}.{stem}" for layer in range(layers) for stem in PROJECTIONS]


@dataclass(frozen=True)
class _Projection:
    """FP8 weight bytes ``[in, out]``, weight scale and input scale of one projection."""

    packed: np.ndarray
    weight_scale: float
    input_scale: float


def _scale_const(network, value: float, keep_alive: list):
    """One-element fp16 constant holding a Q/DQ scale (the Dequantize output type)."""
    data = np.asarray([value], dtype=np.float16)
    keep_alive.append(data)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass(frozen=True)
class QuantContext:
    """Routes the quantized projections through Q/DQ; other projections stay fp16."""

    projections: dict[str, _Projection]
    # trt.Weights holds raw pointers, so every buffer must outlive the engine build.
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, name: str) -> bool:
        return name in self.projections

    def quantize_input(self, network, activation, names):
        """One Quantize/Dequantize on the input shared by ``names``, or None when none is FP8."""
        scales = [self.projections[name].input_scale for name in names if name in self.projections]
        if not scales:
            return None
        if activation.dtype != trt.float16:
            raise ValueError(f"VisualBERT FP8 needs an fp16 activation, got {activation.dtype}")
        scale = _scale_const(network, max(scales), self.keep_alive)
        quantized = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        return network.add_dequantize(quantized, scale, trt.float16).get_output(0)

    def matmul(self, network, dequantized_activation, name: str):
        """``activation @ weight`` for the FP8 weight of ``name`` (fp16 output, no bias)."""
        projection = self.projections[name]
        self.keep_alive.append(projection.packed)
        constant = network.add_constant(
            projection.packed.shape,
            trt.Weights(trt.DataType.FP8, projection.packed.ctypes.data, projection.packed.size),
        ).get_output(0)
        weight = network.add_dequantize(
            constant, _scale_const(network, projection.weight_scale, self.keep_alive), trt.float16
        ).get_output(0)
        return network.add_matrix_multiply(
            dequantized_activation, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.NONE
        ).get_output(0)

    def configure_build(self, options) -> None:
        """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with ``scale = max(abs(weight)) / 448``.

    Returns the raw fp8 bytes and the scale, which is also the dequantize scale.
    """
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def calibration_inputs(config) -> list[tuple[np.ndarray, np.ndarray]]:
    """Seeded (token IDs, region features) pairs of the build-time calibration.

    Each text is ``[CLS]``, random word pieces from the upper fifteen sixteenths of the
    vocabulary (above the reserved and single-character entries) with 15% of them replaced by
    ``[MASK]``, and ``[SEP]``; every other request uses rectified region features, as detector
    features are.
    """
    if config.vocab <= _MASK:
        raise ValueError(
            "VisualBERT FP8 calibration needs the WordPiece [CLS], [SEP] and [MASK] IDs"
        )
    rng = np.random.default_rng(_CALIBRATION_SEED)
    samples = []
    for count, (text_low, text_high), (region_low, region_high) in _CALIBRATION_SHAPES:
        for index in range(count):
            text = int(
                rng.integers(min(text_low, config.positions), min(text_high, config.positions) + 1)
            )
            regions = int(rng.integers(region_low, region_high + 1))
            words = rng.integers(max(config.vocab // 16, _MASK + 1), config.vocab, text - 2)
            words[rng.random(text - 2) < _MASK_RATE] = _MASK
            ids = np.concatenate(([_CLS], words, [_SEP]))
            features = rng.standard_normal((regions, config.visual_width), dtype=np.float32)
            if index % 2:
                features = np.maximum(features, 0.0) * 2.0
            samples.append((ids, features))
    return samples


def calibrate_input_amax(config, weights: dict, samples) -> dict[str, float]:
    """Largest absolute input of every quantized projection over ``samples``.

    Runs the FP32 encoder in PyTorch with the defaults of the native runtime: sequential text
    positions, segment 0 for text and 1 for regions, no alignment and no padding.
    """
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def tensor(name):
        return weights[name].detach().to(device=device, dtype=torch.float32)

    def linear(x, name):
        return torch.nn.functional.linear(x, tensor(f"{name}.weight"), tensor(f"{name}.bias"))

    def norm(x, name):
        return torch.nn.functional.layer_norm(
            x, (config.hidden,), tensor(f"{name}.weight"), tensor(f"{name}.bias"), config.epsilon
        )

    embeddings = "visual_bert.embeddings"
    heads, width = config.heads, config.hidden // config.heads
    amax = dict.fromkeys(module_names(config.layers), 0.0)

    def record(names, x):
        value = float(x.abs().max())
        for name in names:
            amax[name] = max(amax[name], value)

    with torch.inference_mode():
        for ids, features in samples:
            ids = torch.as_tensor(ids, device=device, dtype=torch.long)
            text = tensor(f"{embeddings}.word_embeddings.weight")[ids]
            text = text + tensor(f"{embeddings}.token_type_embeddings.weight")[0]
            text = text + tensor(f"{embeddings}.position_embeddings.weight")[: len(ids)]
            regions = linear(
                torch.as_tensor(features, device=device), f"{embeddings}.visual_projection"
            )
            regions = regions + tensor(f"{embeddings}.visual_position_embeddings.weight")[0]
            regions = regions + tensor(f"{embeddings}.visual_token_type_embeddings.weight")[1]
            x = norm(torch.cat((text, regions)), f"{embeddings}.LayerNorm")
            for layer in range(config.layers):
                prefix = f"{ENCODER}.{layer}"
                record([f"{prefix}.{stem}" for stem in PROJECTIONS[:3]], x)
                query, key, value = (
                    linear(x, f"{prefix}.attention.self.{stem}")
                    .view(-1, heads, width)
                    .transpose(0, 1)
                    for stem in ("query", "key", "value")
                )
                scores = query @ key.transpose(1, 2) / width**0.5
                context = (scores.softmax(-1) @ value).transpose(0, 1).reshape(-1, config.hidden)
                attended = linear(context, f"{prefix}.attention.output.dense")
                x = norm(x + attended, f"{prefix}.attention.output.LayerNorm")
                record([f"{prefix}.intermediate.dense"], x)
                hidden = torch.nn.functional.gelu(linear(x, f"{prefix}.intermediate.dense"))
                record([f"{prefix}.output.dense"], hidden)
                x = norm(x + linear(hidden, f"{prefix}.output.dense"), f"{prefix}.output.LayerNorm")
    return amax


def refuse_quantized_checkpoint(tensor_names) -> None:
    """Raise when the checkpoint is already quantized (scale tensors)."""
    if any(str(name).endswith((".weight_scale", ".input_scale")) for name in tensor_names):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )


def build_quant_context(
    config, weights: dict, quantization: str, *, input_scale_multiplier: float = 1.0
):
    """Quantize the projection weights and calibrate their input scales at build time.

    ``input_scale_multiplier`` only exists for tests that check a mis-scaled build is detected.
    """
    if quantization not in SUPPORTED:
        raise NotImplementedError(
            f"VisualBERT supports quantization {list(SUPPORTED)} or none; got {quantization!r}"
        )
    refuse_quantized_checkpoint(weights)
    amax = calibrate_input_amax(config, weights, calibration_inputs(config))
    projections = {}
    for name, value in amax.items():
        input_scale = value / FP8_E4M3_MAX * input_scale_multiplier
        if not np.isfinite(input_scale) or input_scale <= 0:
            raise ValueError(f"calibration gave no finite positive input scale for {name}")
        matrix = weights[f"{name}.weight"].detach().float().numpy()
        packed, weight_scale = quantize_fp8_weight(np.ascontiguousarray(matrix.T))
        if min(input_scale, weight_scale) < _FP16_MIN_NORMAL:
            raise ValueError(f"FP8 scale of {name} is below the smallest normal fp16 value")
        projections[name] = _Projection(packed, weight_scale, input_scale)
    return QuantContext(projections)
