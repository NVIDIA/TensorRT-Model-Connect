# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BROS FP8 self-quantization with build-time calibration.

``--precision fp16 --quantization fp8`` quantizes the original float checkpoint while the
engine is built; no FP8 checkpoint exists for BROS. Nothing computed from the checkpoint is
stored in this repository: the weight scales and the activation scales are both computed on
every build.

- Weights: FP8 e4m3 with one scale per output channel, ``max(abs(row)) / 448``.
- Activations: one static per-tensor scale per GEMM input, ``max(abs(input)) / 448`` over a
  float32 forward pass of the checkpoint (Transformers ``BrosModel``) on the pages of
  ``calibration_pages.py``, padded to the engine capacity as the runtime does (the max
  statistic of ModelOpt ``FP8_DEFAULT_CFG``). The pass runs in PyTorch on the GPU when one
  is visible, otherwise on the CPU.

Quantized: the feed-forward projections ``intermediate.dense`` and ``output.dense`` of every
encoder layer (the MLP-only recipe of ModelOpt). The attention projections stay fp16: with
query/key/value and the attention output projection also in FP8 the features moved about 1.5
times as much and the engine was slower on B300. The embeddings, the box geometry and its
projection, layer norms, attention, GELU and the pooler stay fp16.
Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul -> + bias
    FP8 weight -> Dequantize(fp16, per output channel) -^

A projection whose input scale is above ``OUTLIER_RATIO`` times the median of its kind has a
massive activation and stays fp16. When ``output.dense`` of a layer stays fp16, that layer's
``intermediate.dense`` stays fp16 too: on TensorRT 11.5 an FP8 ``intermediate.dense`` and GELU
feeding an fp16 ``output.dense`` gave non-finite features.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .calibration_pages import PAGES

FP8_E4M3_MAX = 448.0
QUANTIZATIONS = ("fp8",)
# Smallest normal fp16 value; a smaller Q/DQ scale loses precision as an fp16 constant.
FP16_MIN_NORMAL = 2.0**-14
# An input scale above this multiple of the median of its kind keeps the projection fp16.
OUTLIER_RATIO = 20.0

# GEMM kinds: the name of each in the scale table and the checkpoint projections it covers.
GEMMS = {
    "fc1": ("intermediate.dense",),
    "fc2": ("output.dense",),
}
# Upstream module of each GEMM kind whose input is recorded.
_RECORDED = re.compile(r"^encoder\.layer\.(\d+)\.(intermediate\.dense|output\.dense)$")
_KIND = {
    "intermediate.dense": "fc1",
    "output.dense": "fc2",
}
# Checkpoint names of the box modules before the upstream rename.
LEGACY_KEY_MAPPING = {
    "embeddings.bbox_projection.weight": "bbox_embeddings.bbox_projection.weight",
    "embeddings.bbox_sinusoid_emb.x_pos_emb.inv_freq": "bbox_embeddings.bbox_sinusoid_emb.x_pos_emb.inv_freq",
    "embeddings.bbox_sinusoid_emb.y_pos_emb.inv_freq": "bbox_embeddings.bbox_sinusoid_emb.y_pos_emb.inv_freq",
}
_UNUSED = "embeddings.bbox_sinusoid_emb.inv_freq"
# Tensor-name endings of an already quantized checkpoint.
_SCALE_SUFFIXES = ("weight_scale", "input_scale", "weight_scale_2")
# Page layout of the calibration pages: margins, character width and line height.
_LEFT, _RIGHT, _TOP, _CHAR, _LINE = 0.06, 0.94, 0.05, 0.0105, 0.055


@dataclass(frozen=True)
class FP8Weight:
    """One projection weight as raw e4m3 bytes ``[in, out]`` and its scale per output channel."""

    packed: np.ndarray
    scales: np.ndarray


@dataclass
class QuantContext:
    """Input scale of each quantized GEMM (``layer.N.<kind>``) and the FP8 projection weights."""

    input_scales: dict[str, float]
    weights: dict[str, FP8Weight]
    keep_alive: list = field(default_factory=list)

    def quantized(self, layer: int, kind: str) -> bool:
        """True when GEMM ``kind`` of encoder layer ``layer`` runs in FP8."""
        return f"layer.{layer}.{kind}" in self.input_scales

    def configure(self, builder_config) -> None:
        """Keep per-layer tactic names so the FP8 lowering can be inspected."""
        import tensorrt as trt

        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def _constant(self, network, values):
        array = np.ascontiguousarray(values, dtype=np.float16)
        self.keep_alive.append(array)
        return network.add_constant(array.shape, array).get_output(0)

    def quantize_input(self, network, activation, layer: int, kind: str):
        """``activation -> Quantize -> Dequantize(fp16)`` with the GEMM's static scale."""
        import tensorrt as trt

        if activation.dtype != trt.float16:
            raise ValueError(f"bros FP8 needs an fp16 activation, got {activation.dtype}")
        scale = self._constant(network, [self.input_scales[f"layer.{layer}.{kind}"]])
        quantized = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        return network.add_dequantize(quantized, scale, trt.float16).get_output(0)

    def matmul(self, network, dequantized_activation, prefix: str):
        """``activation @ weight.T`` for the FP8 weight of checkpoint projection ``prefix``."""
        import tensorrt as trt

        weight = self.weights[prefix]
        self.keep_alive.append(weight.packed)
        constant = network.add_constant(
            weight.packed.shape,
            trt.Weights(trt.DataType.FP8, weight.packed.ctypes.data, weight.packed.size),
        ).get_output(0)
        dequantize = network.add_dequantize(
            constant, self._constant(network, weight.scales), trt.float16
        )
        dequantize.axis = 1
        rank = len(dequantized_activation.shape)
        rhs = dequantize.get_output(0)
        if rank > 2:
            shuffle = network.add_shuffle(rhs)
            shuffle.reshape_dims = (1,) * (rank - 2) + tuple(weight.packed.shape)
            rhs = shuffle.get_output(0)
        return network.add_matrix_multiply(
            dequantized_activation, trt.MatrixOperation.NONE, rhs, trt.MatrixOperation.NONE
        ).get_output(0)


def quantize_fp8_weight(weight: np.ndarray) -> FP8Weight:
    """FP8 e4m3 bytes of ``weight.T`` (``[in, out]``), one scale ``amax / 448`` per output row."""
    import ml_dtypes

    values = np.asarray(weight, dtype=np.float32)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("bros FP8 weight must be a finite, non-empty matrix")
    amax = np.abs(values).max(axis=1)
    if (amax <= 0.0).any():
        raise ValueError("bros FP8 weight has an all-zero output channel")
    scales = np.maximum(amax / FP8_E4M3_MAX, FP16_MIN_NORMAL).astype(np.float16)
    scaled = np.clip(values / scales.astype(np.float32)[:, None], -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = np.ascontiguousarray(scaled.T.astype(ml_dtypes.float8_e4m3fn).view(np.uint8))
    return FP8Weight(packed, scales)


def page_words(lines):
    """Words of one calibration page and their ``[left, top, right, bottom]`` page boxes."""
    words, boxes = [], []
    line_height = min(_LINE, (1.0 - 2 * _TOP) / len(lines))
    row = 0
    for line in lines:
        x = _LEFT
        for word in line.split():
            width = _CHAR * len(word)
            if x + width > _RIGHT and x > _LEFT:
                row, x = row + 1, _LEFT
            top = _TOP + row * line_height
            words.append(word)
            boxes.append([x, top, min(x + width, _RIGHT), top + 0.7 * line_height])
            x += width + _CHAR
        row += 1
    if _TOP + row * line_height > 1.0:
        raise ValueError("bros calibration page does not fit on the page")
    return words, boxes


def calibration_inputs(model_dir, capacity: int):
    """Requests (token IDs, boxes, segments) of the calibration pages for the engine capacity.

    Each page alone (split into windows of the capacity when longer), and all pages joined
    and cut into full-capacity windows. Tokens use the checkpoint's uncased BERT vocabulary,
    each word's box is repeated for its WordPiece tokens, and the special tokens get zero boxes.
    """
    from transformers import BertTokenizer

    tokenizer = BertTokenizer(str(Path(model_dir) / "vocab.txt"), do_lower_case=True)
    body = capacity - 2
    pages = []
    for lines in PAGES:
        words, boxes = page_words(lines)
        ids, rects = [], []
        for word, box in zip(words, boxes):
            pieces = tokenizer.encode(word, add_special_tokens=False)
            if not pieces or tokenizer.unk_token_id in pieces:
                raise ValueError(f"bros calibration word {word!r} is not in the vocabulary")
            ids += pieces
            rects += [box] * len(pieces)
        pages.append((ids, rects))
    zero = [0.0, 0.0, 0.0, 0.0]
    requests = []

    def frame(ids, rects, segments=False):
        tokens = [tokenizer.cls_token_id, *ids, tokenizer.sep_token_id]
        types = [int(segments and i > len(tokens) // 2) for i in range(len(tokens))]
        requests.append((tokens, [zero, *rects, zero], types))

    for ids, rects in pages:
        for start in range(0, len(ids), body):
            frame(ids[start : start + body], rects[start : start + body])
    stream_ids = [t for ids, _ in pages for t in ids]
    stream_rects = [r for _, rects in pages for r in rects]
    for start in range(0, len(stream_ids) - body + 1, body):
        frame(stream_ids[start : start + body], stream_rects[start : start + body], segments=True)
    return requests


def activation_amax(config: dict, weights: dict[str, np.ndarray], requests, capacity: int):
    """Largest input magnitude of each GEMM kind (``layer.N.<kind>``) over ``requests``.

    Runs the float32 Transformers ``BrosModel`` on each request padded to ``capacity`` with
    masked pad tokens, as the runtime feeds the engine.
    """
    import torch
    from transformers import BrosConfig, BrosModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    model = BrosModel(BrosConfig.from_dict(dict(config)))
    state = {
        LEGACY_KEY_MAPPING.get(name, name): torch.from_numpy(np.ascontiguousarray(value))
        for name, value in weights.items()
        if name != _UNUSED
    }
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f"bros calibration model mismatch: {missing} {unexpected}")
    model = model.float().to(device).eval()
    amax: dict[str, float] = {}
    hooks = []
    for name, module in model.named_modules():
        match = _RECORDED.match(name)
        if match:
            key = f"layer.{match.group(1)}.{_KIND[match.group(2)]}"

            def record(_module, args, key=key):
                amax[key] = max(amax.get(key, 0.0), float(args[0].detach().abs().max()))

            hooks.append(module.register_forward_pre_hook(record))
    pad = config["pad_token_id"]
    try:
        with torch.inference_mode():
            for tokens, boxes, types in requests:
                count = len(tokens)
                ids = torch.full((1, capacity), pad, dtype=torch.long)
                ids[0, :count] = torch.tensor(tokens)
                bbox = torch.zeros(1, capacity, 4)
                bbox[0, :count] = torch.tensor(boxes, dtype=torch.float32)
                segments = torch.zeros(1, capacity, dtype=torch.long)
                segments[0, :count] = torch.tensor(types)
                mask = torch.zeros(1, capacity, dtype=torch.long)
                mask[0, :count] = 1
                model(
                    input_ids=ids.to(device),
                    bbox=bbox.to(device),
                    token_type_ids=segments.to(device),
                    attention_mask=mask.to(device),
                )
    finally:
        for hook in hooks:
            hook.remove()
        torch.backends.cuda.matmul.allow_tf32 = prev
    return amax


def input_scales_from_amax(amax: dict[str, float], num_layers: int) -> dict[str, float]:
    """Static FP8 input scales ``amax / 448``; outliers of their kind are left out (fp16)."""
    scales: dict[str, float] = {}
    for kind in GEMMS:
        values = {
            f"layer.{layer}.{kind}": amax.get(f"layer.{layer}.{kind}")
            for layer in range(num_layers)
        }
        for name, value in values.items():
            if value is None or not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"bros FP8 calibration found no finite input range for {name}")
        median = float(np.median(list(values.values())))
        for name, value in values.items():
            if value <= OUTLIER_RATIO * median:
                scales[name] = max(value / FP8_E4M3_MAX, FP16_MIN_NORMAL)
    for layer in range(num_layers):
        if f"layer.{layer}.fc2" not in scales:
            scales.pop(f"layer.{layer}.fc1", None)
    return scales


def refuse_quantized_checkpoint(config: dict, weights: dict[str, np.ndarray]) -> None:
    """Raise when the checkpoint is already quantized (``quantization_config`` or scale tensors).

    FP8 self-quantization needs the original float checkpoint.
    """
    if config.get("quantization_config") or any(name.endswith(_SCALE_SUFFIXES) for name in weights):
        raise ValueError("bros FP8 self-quantization needs the original float checkpoint")


def build_quant_context(
    config: dict, weights: dict[str, np.ndarray], quantization: str, *, model_dir, capacity: int
) -> QuantContext:
    """Calibrate the activation scales and quantize the encoder projections for one build."""
    if quantization not in QUANTIZATIONS:
        raise NotImplementedError(
            f"bros supports quantization {QUANTIZATIONS} or none, got {quantization!r}"
        )
    refuse_quantized_checkpoint(config, weights)
    requests = calibration_inputs(model_dir, capacity)
    input_scales = input_scales_from_amax(
        activation_amax(config, weights, requests, capacity), config["num_hidden_layers"]
    )
    if not input_scales:
        raise RuntimeError("bros FP8 calibration left every projection unquantized")
    fp8_weights = {}
    for name in input_scales:
        _, layer, kind = name.split(".")
        for projection in GEMMS[kind]:
            prefix = f"encoder.layer.{layer}.{projection}"
            fp8_weights[prefix] = quantize_fp8_weight(weights[prefix + ".weight"])
    return QuantContext(input_scales=input_scales, weights=fp8_weights)
