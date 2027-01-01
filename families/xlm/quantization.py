# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 quantization of the XLM encoder (``quantization="fp8"``).

No FP8 checkpoint of this model exists, and no scale is stored in the repository: every
scale is computed from the checkpoint while the engine is built.

- Recipe: the attention output projection and both feed-forward projections of every layer
  (ModelOpt ``FP8_DEFAULT_CFG`` for encoders without the query, key and value projections:
  quantizing them raised the KL against FP32 by 30% to 65% and gave no speed). Embeddings,
  query, key and value, attention, norms, GELU and the vocabulary head stay fp16.
- Weights: FP8 e4m3 with one per-tensor scale ``amax / 448``.
- Inputs: static per-tensor scales ``max(|x|) / 448`` (the ModelOpt FP8 max calibration
  statistic). The build first compiles the fp16 engine with one extra output per projection
  input (its largest magnitude), runs it on the passages of ``calibration_text.py`` tokenized
  with the checkpoint's tokenizer (alone, short, joined to the full profile length and with
  masked tokens), and keeps the largest value of each input.
- Dequantize writes fp16; the projection adds its bias in fp16.
"""

import ml_dtypes
import numpy as np
import tensorrt as trt

from .calibration_text import CALIBRATION_TEXT
from .graph import add_constant

FP8_MAX = 448.0
# Quantized projection stems per block. Quantize both feed-forward projections or neither:
# with TensorRT 11.5 an FP8 first GEMM + GELU feeding an fp16 second GEMM gives NaN.
PROJECTIONS = {"attentions": ("out_lin",), "ffns": ("lin1", "lin2")}
# Calibration copies with every MASK_EVERY-th token replaced by the mask, as in masked requests.
MASK_EVERY = 7
SHORT_TOKENS = 14


def input_key(prefix):
    """Input name of a projection ``transformer.<block>.<layer>.<stem>``; None if unquantized."""
    parts = prefix.split(".")
    if len(parts) != 4 or parts[0] != "transformer" or not parts[2].isdigit():
        return None
    return prefix.split(".", 1)[1] if parts[3] in PROJECTIONS.get(parts[1], ()) else None


def calibration_sequences(passages, *, bos, eos, mask, max_length):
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
    return [[bos, *run, eos] for run in runs if run]


def tokenized_calibration(directory, max_length, mask):
    """Calibration sequences tokenized with the checkpoint's tokenizer (needs ``sacremoses``)."""
    from transformers import XLMTokenizer

    tokenizer = XLMTokenizer.from_pretrained(directory, local_files_only=True)
    passages = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in CALIBRATION_TEXT]
    return calibration_sequences(
        passages,
        bos=tokenizer.bos_token_id,
        eos=tokenizer.sep_token_id,
        mask=mask,
        max_length=max_length,
    )


def quantize_weight(weight):
    """FP8 e4m3 bytes of ``weight`` and its per-tensor scale ``amax / 448``."""
    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(values).max()) if values.size else 0.0
    if not np.isfinite(amax) or amax <= 0.0:
        raise ValueError("xlm FP8 needs a finite, nonzero projection weight")
    scale = amax / FP8_MAX
    packed = np.clip(values / np.float32(scale), -FP8_MAX, FP8_MAX).astype(ml_dtypes.float8_e4m3fn)
    return np.ascontiguousarray(packed.view(np.uint8)), scale


class Observer:
    """Calibration graph hook: one ``amax.<input>`` output per quantized projection input."""

    quantized = False

    def __init__(self):
        self.outputs = {}

    def matmul(self, network, x, prefix, weight):
        key = input_key(prefix)
        if key is not None and key not in self.outputs:
            magnitude = network.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
            axes = (1 << len(x.shape)) - 1
            peak = network.add_reduce(magnitude, trt.ReduceOperation.MAX, axes, True).get_output(0)
            output = network.add_cast(peak, trt.float32).get_output(0)
            output.name = "amax." + key
            self.outputs[key] = output
        return None

    def release(self):
        """Nothing to release; ``outputs`` names the calibration outputs after the build."""


def activation_scales(plan, keys, sequences, vocabulary):
    """Run the calibration engine on ``sequences`` and return ``{input: max(|x|) / 448}``."""
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("xlm calibration engine could not be loaded")
    context = engine.create_execution_context()
    longest = max(map(len, sequences))
    ids = torch.zeros((1, longest), dtype=torch.int32, device="cuda")
    positions = torch.arange(longest, dtype=torch.int32, device="cuda")[None]
    logits = torch.empty((1, longest, vocabulary), dtype=torch.float32, device="cuda")
    peaks = {key: torch.zeros((1, 1, 1), dtype=torch.float32, device="cuda") for key in keys}
    running = {key: torch.zeros((1, 1, 1), dtype=torch.float32, device="cuda") for key in keys}
    buffers = {"input_ids": ids, "position_ids": positions, "logits": logits}
    buffers.update({"amax." + key: value for key, value in peaks.items()})
    for name, value in buffers.items():
        context.set_tensor_address(name, value.data_ptr())
    stream = torch.cuda.Stream()
    for sequence in sequences:
        for name in ("input_ids", "position_ids"):
            context.set_input_shape(name, (1, len(sequence)))
        ids[0, : len(sequence)].copy_(torch.tensor(sequence, dtype=torch.int32))
        torch.cuda.synchronize()
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("xlm calibration run failed")
        stream.synchronize()
        for key in keys:
            torch.maximum(running[key], peaks[key], out=running[key])
    scales = {}
    for key in keys:
        amax = float(running[key].item())
        if not np.isfinite(amax) or amax <= 0.0:
            raise ValueError(f"xlm calibration found no usable range for {key}")
        scales[key] = amax / FP8_MAX
    return scales


class FP8Projections:
    """Graph hook: FP8 Quantize/Dequantize for the recipe projections."""

    quantized = True

    def __init__(self, input_scales):
        self.input_scales = dict(input_scales)
        self.inputs = {}
        # TensorRT reads the FP8 weight bytes when the engine is built.
        self.arrays = []

    def matmul(self, network, x, prefix, weight):
        key = input_key(prefix)
        if key is None:
            return None
        if key not in self.input_scales:
            raise ValueError(f"xlm FP8 has no input scale for {key}")
        packed, weight_scale = quantize_weight(weight)

        def product(network, x):
            if key not in self.inputs:
                scale = add_constant(network, (1,), [self.input_scales[key]], np.float16)
                quantized = network.add_quantize(x, scale, trt.DataType.FP8).get_output(0)
                dequantized = network.add_dequantize(quantized, scale, trt.float16)
                self.inputs[key] = dequantized.get_output(0)
            self.arrays.append(packed)
            shape = (1,) * (len(x.shape) - 2) + packed.shape
            constant = network.add_constant(
                shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
            ).get_output(0)
            scale = add_constant(network, (1,), [weight_scale], np.float16)
            dequantized = network.add_dequantize(constant, scale, trt.float16).get_output(0)
            none, transpose = trt.MatrixOperation.NONE, trt.MatrixOperation.TRANSPOSE
            result = network.add_matrix_multiply(self.inputs[key], none, dequantized, transpose)
            return result.get_output(0)

        return product

    def release(self):
        """Drop the weight bytes and the cached input tensors after a build."""
        self.arrays.clear()
        self.inputs.clear()
