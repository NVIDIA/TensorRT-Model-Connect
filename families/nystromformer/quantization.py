# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 quantization of the Nyströmformer encoder (``quantization="fp8"``).

No FP8 checkpoint of this model exists, and no scale is stored in the repository: every
scale is computed from the checkpoint while the engine is built.

- Recipe: the query, key, value, intermediate and output projections of every layer (the
  ``roberta`` family recipe without the attention output projection, which gave no speed
  and more loss here). Embeddings, the value convolution, the attention output projection,
  norms and the masked-language-model head stay fp16.
- Weights: FP8 e4m3 with one per-tensor scale ``amax / 448``.
- Inputs: static per-tensor scales ``max(|x|) / 448`` (the ModelOpt FP8 max calibration
  statistic). The build first compiles the fp16 engine with one extra output per projection
  input (its largest magnitude), runs it on the passages of ``calibration_text.py`` tokenized
  with the checkpoint's tokenizer (alone, joined to full length and with masked tokens), and
  keeps the largest value of each input. Query, key and value share one input Quantize.
- Dequantize writes fp16; the projection adds its bias in fp16.
"""

import ml_dtypes
import numpy as np
import tensorrt as trt

from .calibration_text import CALIBRATION_TEXT

FP8_MAX = 448.0
PROJECTIONS = (
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "intermediate.dense",
    "output.dense",
)
# Calibration copies with every MASK_EVERY-th token replaced by [MASK], as in masked requests.
MASK_EVERY = 7
SHORT_TOKENS = 14


def input_key(name):
    """Name of the input a projection reads; query, key and value share one."""
    stem = name.split(".encoder.", 1)[-1]
    parts = stem.split(".")
    if (
        len(parts) < 4
        or parts[0] != "layer"
        or not parts[1].isdigit()
        or ".".join(parts[2:]) not in PROJECTIONS
    ):
        return None
    if parts[2:4] == ["attention", "self"]:
        return ".".join(parts[:4])
    return stem


def calibration_sequences(passages, *, cls, sep, mask, max_length):
    """Framed token sequences for calibration from tokenized passages (no special tokens)."""
    body = max_length - 2
    stream = [token for passage in passages for token in passage]
    runs = [passage[:body] for passage in passages]
    runs += [passage[:SHORT_TOKENS] for passage in passages]
    runs += [stream[start : start + body] for start in range(0, len(stream) - body + 1, body)]
    runs += [
        [mask if index % MASK_EVERY == MASK_EVERY - 1 else token for index, token in enumerate(run)]
        for run in list(runs)
    ]
    return [[cls, *run, sep] for run in runs if run]


def tokenized_calibration(directory, max_length):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    passages = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in CALIBRATION_TEXT]
    return calibration_sequences(
        passages,
        cls=tokenizer.cls_token_id,
        sep=tokenizer.sep_token_id,
        mask=tokenizer.mask_token_id,
        max_length=max_length,
    )


def quantize_weight(weight):
    """FP8 e4m3 bytes of ``weight`` and its per-tensor scale ``amax / 448``."""
    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(values).max()) if values.size else 0.0
    if not np.isfinite(amax) or amax <= 0.0:
        raise ValueError("nystromformer FP8 needs a finite, nonzero projection weight")
    scale = amax / FP8_MAX
    packed = np.clip(values / np.float32(scale), -FP8_MAX, FP8_MAX).astype(ml_dtypes.float8_e4m3fn)
    return np.ascontiguousarray(packed.view(np.uint8)), scale


class Observer:
    """Calibration graph hook: one ``amax.<input>`` output per quantized projection input."""

    def __init__(self):
        self.outputs = {}

    def linear(self, graph, x, name, width):
        key = input_key(name)
        if key is not None and key not in self.outputs:
            network = graph.network
            magnitude = network.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
            peak = network.add_reduce(magnitude, trt.ReduceOperation.MAX, 0b11, True)
            output = graph.cast(peak.get_output(0), trt.float32)
            output.name = "amax." + key
            self.outputs[key] = output
        return None


def activation_scales(plan, keys, sequences, vocabulary):
    """Run the calibration engine on ``sequences`` and return ``{input: max(|x|) / 448}``."""
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("nystromformer calibration engine could not be loaded")
    context = engine.create_execution_context()
    longest = max(map(len, sequences))
    ids = torch.zeros(longest, dtype=torch.int32, device="cuda")
    positions = torch.arange(2, longest + 2, dtype=torch.int32, device="cuda")
    logits = torch.empty((longest, vocabulary), dtype=torch.float32, device="cuda")
    peaks = {key: torch.zeros((1, 1), dtype=torch.float32, device="cuda") for key in keys}
    running = {key: torch.zeros((1, 1), dtype=torch.float32, device="cuda") for key in keys}
    buffers = {"input_ids": ids, "position_ids": positions, "logits": logits}
    buffers.update({"amax." + key: value for key, value in peaks.items()})
    for name, value in buffers.items():
        context.set_tensor_address(name, value.data_ptr())
    stream = torch.cuda.Stream()
    for sequence in sequences:
        for name in ("input_ids", "position_ids"):
            context.set_input_shape(name, (len(sequence),))
        ids[: len(sequence)].copy_(torch.tensor(sequence, dtype=torch.int32))
        torch.cuda.synchronize()
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("nystromformer calibration run failed")
        stream.synchronize()
        for key in keys:
            torch.maximum(running[key], peaks[key], out=running[key])
    scales = {}
    for key in keys:
        amax = float(running[key].item())
        if not np.isfinite(amax) or amax <= 0.0:
            raise ValueError(f"nystromformer calibration found no usable range for {key}")
        scales[key] = amax / FP8_MAX
    return scales


class FP8Projections:
    """Graph hook: FP8 Quantize/Dequantize for the recipe projections."""

    quantized = True

    def __init__(self, input_scales):
        self.input_scales = dict(input_scales)
        self.inputs = {}

    def linear(self, graph, x, name, width):
        key = input_key(name)
        if key is None:
            return None
        if key not in self.input_scales:
            raise ValueError(f"nystromformer FP8 has no input scale for {key}")
        network = graph.network
        if key not in self.inputs:
            scale = graph.constant([self.input_scales[key]], np.float16)
            quantized = network.add_quantize(x, scale, trt.DataType.FP8).get_output(0)
            self.inputs[key] = network.add_dequantize(quantized, scale, trt.float16).get_output(0)
        packed, weight_scale = quantize_weight(graph.weight(name + ".weight", (width, x.shape[-1])))
        graph.arrays.append(packed)
        weight = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        weight = network.add_dequantize(
            weight, graph.constant([weight_scale], np.float16), trt.float16
        ).get_output(0)
        bias = graph.constant(graph.weight(name + ".bias", (width,))[None, :])
        return graph.add(graph.matmul(self.inputs[key], weight, transpose=True), bias)
