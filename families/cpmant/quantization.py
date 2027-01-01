# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 quantization of the CPM-Ant transformer projections, computed while the engine is built.

Weights: every quantized projection weight becomes FP8 e4m3 with one per-tensor scale,
``max(abs(weight)) / 448``, which is also its dequantize scale.

Activations: each projection input gets one static per-tensor scale,
``max(abs(input)) / 448``. The maxima are measured during the build: an fp16 engine of
the same graph reports the largest absolute input of every projection while it runs
the family's calibration text (``calibration_text.txt``: each paragraph as a prefill
followed by greedy decode steps, and long windows over all paragraphs), and the FP8
engine is built from those scales. No scale or quantized weight is stored.

Query, key and value share one input and so one input scale; so do the two FFN input
projections (``w_0``, ``w_1``). The embeddings, norms, attention products, position
bias and the LM head stay as in the fp16 build.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
# Smallest normal fp16 value: a Q/DQ scale is an fp16 constant in the fp16 engine.
MIN_SCALE = 2.0**-14
# One activation scale per projection input of a layer; the value is the projections
# that read that input.
INPUTS = {
    "self_att.self_attention.project_qkv": ("project_q", "project_k", "project_v"),
    "self_att.self_attention.attention_out": ("attention_out",),
    "ffn.ffn.w_in": ("w_in.w_0", "w_in.w_1"),
    "ffn.ffn.w_out": ("w_out",),
}
CALIBRATION_TEXT = Path(__file__).with_name("calibration_text.txt")
# Greedy decode steps after each calibration prefill, so decode-time inputs are measured.
DECODE_STEPS = 16
# Long calibration windows start every WINDOW_STRIDE tokens of the concatenated text.
WINDOW_STRIDE = 256
MIN_WINDOW = 512
AMAX_PREFIX = "amax:"


def input_names(num_layers: int) -> tuple[str, ...]:
    """Every quantized projection input, ``encoder.layers.<i>.<input>``."""
    return tuple(f"encoder.layers.{index}.{name}" for index in range(num_layers) for name in INPUTS)


def quantize_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the raw FP8 e4m3 bytes of one weight and its per-tensor scale."""
    import torch

    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.max(np.abs(values))) if values.size else 0.0
    if not np.isfinite(amax) or amax <= 0.0:
        raise ValueError("FP8 weight needs a finite, positive maximum to scale from")
    scale = max(amax / FP8_E4M3_MAX, MIN_SCALE)
    scaled = np.clip(values / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    fp8 = torch.from_numpy(np.ascontiguousarray(scaled)).to(torch.float8_e4m3fn)
    return np.ascontiguousarray(fp8.view(torch.uint8).numpy()), scale


def input_scale(amax: float) -> float:
    """Static FP8 input scale from the largest absolute calibration input."""
    if not np.isfinite(amax) or amax <= 0.0:
        raise ValueError(f"FP8 calibration measured an unusable input maximum {amax!r}")
    return max(float(amax) / FP8_E4M3_MAX, MIN_SCALE)


def _paragraphs() -> list[str]:
    text = CALIBRATION_TEXT.read_text(encoding="utf-8")
    return [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]


def calibration_sequences(tokenizer, limit: int) -> list[list[int]]:
    """Token IDs (with BOS) of each paragraph, then long windows over all of them.

    ``limit`` is the most user tokens one sequence may hold, so that the prefill and
    the decode steps fit the calibration engine.
    """
    if limit <= 0:
        raise ValueError("CPM-Ant calibration needs room for at least one token")
    paragraphs = _paragraphs()
    encoded = [list(tokenizer.encode(paragraph)) for paragraph in paragraphs]
    if any(len(ids) < 2 for ids in encoded):
        raise ValueError("CPM-Ant calibration paragraphs must not be empty")
    bos = encoded[0][0]
    sequences = [ids[:limit] for ids in encoded]
    body = [token for ids in encoded for token in ids[1:]]
    for start in range(0, len(body), WINDOW_STRIDE):
        window = body[start : start + limit - 1]
        if len(window) < min(MIN_WINDOW, limit - 1):
            break
        sequences.append([bos, *window])
    return sequences


def _observe(plan: bytes, config, capacity: int, sequences, logger) -> dict[str, float]:
    import tensorrt as trt
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CPM-Ant FP8 calibration runs an fp16 engine and needs a CUDA device")
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("TensorRT could not load the CPM-Ant calibration engine")
    stream = torch.cuda.Stream()
    contexts = []
    for profile in (0, 1):
        context = engine.create_execution_context()
        context.set_optimization_profile_async(profile, stream.cuda_stream)
        contexts.append(context)
    shape = (1, config.num_attention_heads, capacity, config.dim_head)
    buffers = {"logits": torch.empty((1, config.vocab_size), dtype=torch.float32, device="cuda")}
    for index in range(config.num_hidden_layers):
        for kind in "kv":
            cache = torch.zeros(shape, dtype=torch.float16, device="cuda")
            buffers[f"cache_{kind}_{index}"] = buffers[f"present_{kind}_{index}"] = cache
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if name.startswith(AMAX_PREFIX):
            buffers[name] = torch.zeros((1, 1), dtype=torch.float32, device="cuda")
    key_positions = torch.arange(capacity, dtype=torch.int32, device="cuda")
    for context in contexts:
        for name, tensor in buffers.items():
            context.set_tensor_address(name, tensor.data_ptr())
    trained = [
        config.vocab_size + 2 * config.prompt_length + offset
        for offset in range(config.prompt_length)
    ]
    amax: dict[str, float] = {}

    def run(context, tokens, length):
        count = len(tokens)
        inputs = {
            "token_id": torch.tensor(tokens, dtype=torch.int32, device="cuda"),
            "position_id": torch.arange(length, length + count, dtype=torch.int32, device="cuda"),
            "cache_write_indices": torch.tensor([length], dtype=torch.int32, device="cuda"),
            "key_value_lengths": torch.tensor([length + count], dtype=torch.int32, device="cuda"),
        }
        rows = min((length + count + 31) // 32 * 32, capacity)
        for name, tensor in inputs.items():
            context.set_input_shape(name, tuple(tensor.shape))
            context.set_tensor_address(name, tensor.data_ptr())
        context.set_input_shape("key_positions", (rows,))
        context.set_tensor_address("key_positions", key_positions.data_ptr())
        torch.cuda.synchronize()
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT could not run the CPM-Ant calibration engine")
        stream.synchronize()
        for name, tensor in buffers.items():
            if name.startswith(AMAX_PREFIX):
                key = name[len(AMAX_PREFIX) :]
                amax[key] = max(amax.get(key, 0.0), float(tensor.max()))
        # ID zero is padding and never generated.
        return int(buffers["logits"][0, 1:].argmax()) + 1

    for ids in sequences:
        token = run(contexts[0], trained + list(ids), 0)
        length = len(trained) + len(ids)
        for _ in range(min(DECODE_STEPS, capacity - length)):
            token = run(contexts[1], [token], length)
            length += 1
    return amax


def calibrate_input_scales(config, weights, capacity: int, tokenizer, logger) -> dict[str, float]:
    """Build an fp16 engine that reports projection inputs, run the calibration text, scale."""
    from .graph import build_engine

    names = input_names(config.num_hidden_layers)
    plan = build_engine(
        config, weights, capacity=capacity, verbose=False, precision="fp16", observe=True
    )
    limit = capacity - config.prompt_length - DECODE_STEPS
    amax = _observe(plan, config, capacity, calibration_sequences(tokenizer, limit), logger)
    missing = sorted(set(names) - amax.keys())
    if missing:
        raise RuntimeError(f"CPM-Ant FP8 calibration measured no input for {missing}")
    return {name: input_scale(amax[name]) for name in names}
