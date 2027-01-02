# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 quantization of the xLSTM projections, computed while the engine is built.

Weights: each quantized projection weight becomes FP8 e4m3 with one per-tensor scale,
``max(abs(weight)) / 448``, which is also its dequantize scale.

Activations: each quantized projection input gets one static per-tensor scale,
``max(abs(input)) / 448``. The maxima are measured during the build: a bf16 engine of
the same graph reports the largest absolute input of every projection while it runs
the family's calibration text (``calibration_text.txt``), and the FP8 engine is built
from those scales. No scale or quantized weight is stored.

In every block the mLSTM input (shared by the q, k, v and output-gate projections), the
mLSTM output projection, the FFN input (shared by ``proj_up_gate`` and ``proj_up``) and
the FFN down projection are quantized. The embeddings, the input and forget gate
projections, norms, the recurrence and the LM head stay as in the bf16 build.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
CALIBRATION_TEXT = Path(__file__).with_name("calibration_text.txt")
# Greedy decode steps after each calibration paragraph, so decode-time inputs are measured.
DECODE_STEPS = 16
# Most tokens in one calibration sequence (the long one holds all paragraphs).
MAX_TOKENS = 4096
# An input whose maximum is above this multiple of the median of its kind stays in bf16.
OUTLIER_RATIO = 20.0


@dataclass(frozen=True)
class InputScale:
    """Static FP8 quantization of one projection input, from its calibrated maximum."""

    amax: float

    def __post_init__(self):
        if not np.isfinite(self.amax) or self.amax <= 0.0:
            raise ValueError(f"xlstm calibration measured an unusable input maximum {self.amax!r}")

    @property
    def scale(self) -> float:
        """Per-tensor input scale ``amax / 448``."""
        return self.amax / FP8_E4M3_MAX


def _fp32(graph, value):
    weights = np.asarray([value], dtype=np.float32)
    graph.constants.append(weights)
    return graph.network.add_constant((1,), weights).get_output(0)


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the raw FP8 e4m3 bytes of one weight and its per-tensor scale."""
    import torch

    values = torch.from_numpy(np.ascontiguousarray(weight, dtype=np.float32))
    amax = float(values.abs().max()) if values.numel() else 0.0
    if not np.isfinite(amax) or amax <= 0.0:
        raise ValueError("xlstm FP8 weight needs a finite, positive maximum to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = (values / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    fp8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    return np.ascontiguousarray(fp8), scale


def quantized_weight(graph, key, shape):
    """Dequantized FP8 weight of one projection, in the GEMM type of ``graph``."""
    import tensorrt as trt

    network = graph.network
    data, scale = quantize_fp8_weight(graph.checkpoint.get(key, shape))
    graph.constants.append(data)
    constant = network.add_constant(shape, trt.Weights(trt.fp8, data.ctypes.data, data.size))
    return network.add_dequantize(
        constant.get_output(0), _fp32(graph, scale), graph.gemm_type
    ).get_output(0)


def quantize_input(graph, x, spec: InputScale):
    """Quantize and dequantize one FP32 projection input with its static FP8 scale."""
    import tensorrt as trt

    network = graph.network
    scale = _fp32(graph, spec.scale)
    quantized = network.add_quantize(x, scale, trt.fp8).get_output(0)
    return network.add_dequantize(quantized, scale, graph.gemm_type).get_output(0)


def _paragraphs() -> list[str]:
    text = CALIBRATION_TEXT.read_text(encoding="utf-8")
    return [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]


def calibration_sequences(encode, config, limit: int) -> list[list[int]]:
    """Token IDs of each paragraph (BOS first when the checkpoint inserts it), then all
    paragraphs as one long sequence. ``limit`` is the most tokens one sequence may hold
    before its greedy decode steps."""
    if limit < 2:
        raise ValueError("xlstm calibration needs room for at least two tokens")
    head = [config.bos] if config.prepend_bos else []
    encoded = [list(encode(paragraph)) for paragraph in _paragraphs()]
    if not encoded or any(not ids for ids in encoded):
        raise ValueError("xlstm calibration paragraphs must not be empty")
    sequences = [(head + ids)[:limit] for ids in encoded]
    sequences.append((head + [token for ids in encoded for token in ids])[:limit])
    return sequences


def observe(plan, config, sequences, logger) -> dict[str, float]:
    """Run each sequence through a calibration engine and return the input maxima."""
    import tensorrt as trt
    import torch

    from .network import AMAX_PREFIX

    if not torch.cuda.is_available():
        raise RuntimeError("xlstm FP8 calibration runs a bf16 engine and needs a CUDA device")
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("TensorRT could not load the xlstm calibration engine")
    context = engine.create_execution_context()
    stream = torch.cuda.Stream()
    token = torch.zeros((1,), dtype=torch.int32, device="cuda")
    logits = torch.empty((1, config.vocab), dtype=torch.float32, device="cuda")
    assert context.set_tensor_address("token_id", token.data_ptr())
    assert context.set_tensor_address("logits", logits.data_ptr())
    banks = []
    for layer in range(config.layers):
        for kind, shape in zip("cnm", config.state_shapes, strict=True):
            pair = [torch.zeros(shape, dtype=torch.float32, device="cuda") for _ in range(2)]
            banks.append((f"{kind}_{layer}", f"present_{kind}_{layer}", pair))
    peaks = {}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if name.startswith(AMAX_PREFIX):
            peak = peaks[name.removeprefix(AMAX_PREFIX)] = torch.zeros((1, 1), device="cuda")
            assert context.set_tensor_address(name, peak.data_ptr())
    amax = {name: torch.zeros((1, 1), device="cuda") for name in peaks}

    def step(value, bank):
        token.fill_(value)
        for name, present, pair in banks:
            assert context.set_tensor_address(name, pair[bank].data_ptr())
            assert context.set_tensor_address(present, pair[1 - bank].data_ptr())
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT could not run the xlstm calibration engine")
        stream.synchronize()
        for name, peak in peaks.items():
            torch.maximum(amax[name], peak, out=amax[name])
        return int(logits[0].argmax())

    with torch.cuda.stream(stream):
        for ids in sequences:
            for _, _, pair in banks:
                pair[0].zero_()
            bank = 0
            for value in ids:
                following = step(value, bank)
                bank = 1 - bank
            for _ in range(DECODE_STEPS):
                following = step(following, bank)
                bank = 1 - bank
    return {name: float(value) for name, value in amax.items()}


def select_input_scales(amax: dict[str, float], config) -> dict[str, InputScale]:
    """FP8 scales of every quantized input, except outliers: an input whose maximum is
    above ``OUTLIER_RATIO`` times the median of its kind stays in bf16 (one per-tensor
    scale would leave its other values with few FP8 steps)."""
    from .network import INPUT_KINDS, input_names

    names = input_names(config)
    missing = sorted(set(names) - amax.keys())
    if missing:
        raise RuntimeError(f"xlstm calibration measured no input for {missing}")
    medians = {
        kind: float(np.median([amax[name] for name in names if name.endswith("." + kind)]))
        for kind in INPUT_KINDS
    }
    scales = {}
    for name in names:
        kind = next(kind for kind in INPUT_KINDS if name.endswith("." + kind))
        if amax[name] <= OUTLIER_RATIO * medians[kind]:
            scales[name] = InputScale(amax[name])
    return scales


def calibrate(directory, config) -> dict[str, InputScale]:
    """Build a bf16 engine that reports projection inputs, run the calibration text and
    return the static FP8 scale of every quantized input."""
    import tensorrt as trt
    from tokenizers import Tokenizer

    from .network import build_plan

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    sequences = calibration_sequences(
        lambda text: tokenizer.encode(text, add_special_tokens=False).ids,
        config,
        MAX_TOKENS - DECODE_STEPS,
    )
    plan = build_plan(directory, config, False, precision="bf16", observe=True)
    amax = observe(plan, config, sequences, trt.Logger(trt.Logger.WARNING))
    return select_input_scales(amax, config)
