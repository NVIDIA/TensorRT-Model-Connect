# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reformer FP8 self-quantization: weight and activation scales are computed at build time.

FP8 (``quantization="fp8"``, fp16 build) quantizes the checkpoint while the engine is built;
no FP8 checkpoint exists for Reformer and no scale is stored in the repository.

* Weights: one per-tensor scale per projection, ``max(max(abs(weight)) / 448, 2**-24)``
  (448 is the largest finite e4m3 value), and the e4m3 bytes become an engine constant.
* Activations: one static per-tensor scale per projection input, ``amax / 448``. The amax is
  measured on every build by a float32 PyTorch pass of the checkpoint over
  ``CALIBRATION_TEXT`` (a fixed English text in Reformer's byte encoding, cut into windows of
  the longest supported sequence), the same statistic as ModelOpt max calibration.

Recipe (no official FP8 recipe exists for Reformer; this follows the public BERT and GPT
recipes): the query, key and value projections of the local-attention layers, the value
projection of the LSH layers, the attention output projection and both feed-forward
projections of every layer. The LSH shared query-key projection stays an fp32 GEMM (as in
the fp16 build: TensorRT 11.5 computes wrong LSH attention from a 16-bit query-key); the
embeddings, layer norms, attention, residual streams and the LM head keep their fp16 build
precision. Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul -> cast fp32 (+ bias)
    FP8 weight -> Dequantize(fp16) ----------------^
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import ml_dtypes
import numpy as np
import tensorrt as trt

from .config import ReformerConfig
from .weights import ReformerWeights

FP8_E4M3_MAX = 448.0
# Smallest weight or activation scale: keeps an all-zero tensor from getting a zero scale.
SCALE_FLOOR = 2.0**-24
QUANTIZATIONS = ("fp8",)

# Projection inputs, by the ``LayerWeights`` fields that read them.
_INPUTS = {
    "query_weight": "attention",
    "key_weight": "attention",
    "value_weight": "attention",
    "attn_out_weight": "attention_output",
    "ff_dense_weight": "feed_forward",
    "ff_out_weight": "feed_forward_output",
}

CALIBRATION_TEXT = """\
The '''river delta''' is a landform that forms where a river flows into a slower body of water, \
such as a lake or the sea. As the current slows, the river drops the sand, silt and clay it has \
carried for hundreds of kilometres, and over many centuries these layers build a broad, flat plain \
that is often split into several channels. Deltas are among the most fertile regions on Earth, and \
many early farming towns grew up on them.

== History ==
In the early 19th century, surveyors began to map the larger deltas in detail. Their maps showed \
that the channels moved from year to year: a flood in 1824 cut a new mouth about 12 km to the east, \
while the old channel filled with mud within two decades. Engineers later built levees and locks to \
hold the main channel in place, which made shipping easier but starved the coast of new sediment.

== Geography ==
A typical delta has three parts:
* the '''upper delta plain''', which floods only during the highest water;
* the '''lower delta plain''', with tidal creeks, marshes and lagoons;
* the '''delta front''', a gentle slope below sea level where most sand settles.

The population of the region rose from 250,000 in 1900 to more than 3.4 million in 2010 \
[[Census|(census data)]]. About 60% of the land is used for rice, wheat and vegetables, and the rest \
is covered by towns, roads and protected wetlands.

== Science and computing ==
Modern studies of deltas rely on satellite images and on numerical models that solve the equations \
of fluid flow on a grid of cells. A model with 1,000 by 1,000 cells and a time step of 10 seconds \
needs about 8.6 million steps to simulate one day, so researchers run it on clusters of computers. \
The results are compared with field measurements of water level, salinity and sediment load taken \
at fixed stations every 15 minutes.

See also: [[Estuary]], [[Alluvial fan]], [[Sea level rise]].

<page><title>Mathematics of tides</title><text>The tide at a given port can be written as a sum of \
simple waves, each with its own period, height and phase. The two largest parts are the principal \
lunar wave (period 12.42 hours) and the principal solar wave (period 12.00 hours); when they are in \
step, around new moon and full moon, the range is largest and the tides are called ''spring \
tides''. Tables printed for each harbour list the times of high and low water for every day of the \
year.</text></page>
"""


def calibration_windows(config: ReformerConfig) -> list[list[int]]:
    """``CALIBRATION_TEXT`` as token windows of the longest supported sequence (the last one
    ends at the end of the text), in Reformer's byte encoding (``byte + 2``)."""
    ids = [byte + 2 for byte in CALIBRATION_TEXT.encode("utf-8")]
    length = min(config.max_supported_sequence_length, len(ids))
    starts = list(range(0, len(ids) - length + 1, length))
    if starts[-1] != len(ids) - length:
        starts.append(len(ids) - length)
    return [ids[start : start + length] for start in starts]


def activation_amax(
    config: ReformerConfig, weights: ReformerWeights, windows: list[list[int]]
) -> dict[str, float]:
    """``max(abs(input))`` of every projection input over ``windows`` (float32 PyTorch pass
    of the engine's math, prefill of each window), keyed ``"<layer>.<input>"``."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amax: dict[str, float] = {}
    with torch.inference_mode():
        for ids in windows:
            for name, value in _forward_amax(config, weights, ids, torch, device).items():
                amax[name] = max(amax.get(name, 0.0), value)
    return amax


def _forward_amax(config: ReformerConfig, weights: ReformerWeights, ids, torch, device):
    def tensor(array):
        return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).to(device)

    matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        count, heads, head_dim = len(ids), config.num_attention_heads, config.attention_head_size
        positions = torch.arange(count, device=device)
        x = tensor(weights.word_embeddings)[torch.tensor(ids, device=device)]
        if config.axial_pos_embds:
            stride = config.axial_pos_shape[1]
            x = x + torch.cat(
                [
                    tensor(weights.axial_pos_0)[positions // stride],
                    tensor(weights.axial_pos_1)[positions % stride],
                ],
                dim=-1,
            )
        else:
            x = x + tensor(weights.pos_embeddings)[positions]
        q_pos, k_pos = positions[:, None], positions[None, :]
        causal = k_pos <= q_pos
        chunk = config.local_attn_chunk_length
        start = torch.clamp(q_pos // chunk - config.local_num_chunks_before, min=0) * chunk
        local = causal & (k_pos >= start)
        not_self = k_pos != q_pos

        def rows_to_heads(rows):
            return rows.reshape(count, heads, head_dim).transpose(0, 1)

        amax: dict[str, float] = {}
        attn_output, hidden = x, x
        for index, layer in enumerate(weights.layers):
            normed = torch.nn.functional.layer_norm(
                hidden,
                (config.hidden_size,),
                tensor(layer.attn_ln_weight),
                tensor(layer.attn_ln_bias),
                config.layer_norm_eps,
            )
            amax[f"{index}.attention"] = float(normed.abs().max())
            value = rows_to_heads(normed @ tensor(layer.value_weight).T)
            if layer.kind == "local":
                query = rows_to_heads(normed @ tensor(layer.query_weight).T)
                key = rows_to_heads(normed @ tensor(layer.key_weight).T) / math.sqrt(head_dim)
                scores = (query @ key.transpose(1, 2)).masked_fill(~local, -1.0e9)
            else:
                query = rows_to_heads(normed @ tensor(layer.query_key_weight).T)
                key = query / torch.sqrt(query.square().mean(-1, keepdim=True) + 1.0e-6)
                key = key / math.sqrt(head_dim)
                scores = (query @ key.transpose(1, 2)).masked_fill(~causal, -1.0e9)
                scores = scores.masked_fill(~not_self, -1.0e5)
            context = (scores.softmax(-1) @ value).transpose(0, 1).reshape(count, -1)
            amax[f"{index}.attention_output"] = float(context.abs().max())
            attn_output = attn_output + context @ tensor(layer.attn_out_weight).T
            ff_norm = torch.nn.functional.layer_norm(
                attn_output,
                (config.hidden_size,),
                tensor(layer.ff_ln_weight),
                tensor(layer.ff_ln_bias),
                config.layer_norm_eps,
            )
            amax[f"{index}.feed_forward"] = float(ff_norm.abs().max())
            inner = torch.relu(
                ff_norm @ tensor(layer.ff_dense_weight).T + tensor(layer.ff_dense_bias)
            )
            amax[f"{index}.feed_forward_output"] = float(inner.abs().max())
            hidden = hidden + inner @ tensor(layer.ff_out_weight).T + tensor(layer.ff_out_bias)
        return amax
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and its per-tensor scale ``max(amax / 448, 2**-24)``."""
    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(values).max())
    if not math.isfinite(amax):
        raise ValueError("Reformer weight has a non-finite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, SCALE_FLOOR)
    codes = np.clip(values / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX).astype(ml_dtypes.float8_e4m3fn)
    return np.ascontiguousarray(codes.view(np.uint8)), scale


@dataclass
class FP8Context:
    """Static FP8 activation scales and the projections they quantize, by weight identity."""

    input_scales: dict[int, float]
    keep_alive: list = field(default_factory=list)

    @classmethod
    def calibrate(cls, config: ReformerConfig, weights: ReformerWeights) -> "FP8Context":
        """Measure the activation amax on ``CALIBRATION_TEXT`` and map it to every quantized
        projection. Fails if any projection input has no finite, positive amax."""
        amax = activation_amax(config, weights, calibration_windows(config))
        scales: dict[int, float] = {}
        for index, layer in enumerate(weights.layers):
            for field_name, stem in _INPUTS.items():
                weight = getattr(layer, field_name)
                if weight is None:
                    continue
                value = amax.get(f"{index}.{stem}")
                if value is None or not math.isfinite(value) or value <= 0.0:
                    raise RuntimeError(
                        f"Reformer FP8 calibration found no usable amax for layer {index} {stem}"
                    )
                scales[id(weight)] = max(value / FP8_E4M3_MAX, SCALE_FLOOR)
        return cls(scales)

    def quantizes(self, weight: np.ndarray) -> bool:
        return id(weight) in self.input_scales

    def _scale(self, network: trt.INetworkDefinition, value: float) -> trt.ITensor:
        array = np.asarray([value], dtype=np.float16)
        self.keep_alive.append(array)
        return network.add_constant((1,), trt.Weights(array)).get_output(0)

    def matmul(
        self, network: trt.INetworkDefinition, activation: trt.ITensor, weight: np.ndarray
    ) -> trt.ITensor:
        """``activation @ weight.T`` as an FP8 GEMM with an fp16 result; ``activation`` is fp16."""
        codes, weight_scale = quantize_fp8_weight(weight)
        self.keep_alive.append(codes)
        constant = network.add_constant(
            codes.shape, trt.Weights(trt.DataType.FP8, codes.ctypes.data, codes.size)
        ).get_output(0)
        dequantized_weight = network.add_dequantize(
            constant, self._scale(network, weight_scale), trt.float16
        ).get_output(0)
        scale = self._scale(network, self.input_scales[id(weight)])
        quantized = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        dequantized = network.add_dequantize(quantized, scale, trt.float16).get_output(0)
        return network.add_matrix_multiply(
            dequantized, trt.MatrixOperation.NONE, dequantized_weight, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
