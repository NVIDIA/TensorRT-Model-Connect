# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Teacher-forced comparison of a bundle decoder with the float32 reference logits.

A float16 or FP8 decoder need not reproduce the float32 greedy tokens exactly, so its E2E case
feeds the reference prompt and greedy tokens one at a time, as the native loop does, and
compares the logits that predict each generated token.
"""

import json
from pathlib import Path
import struct

import numpy as np


def read_section(bundle: Path, name: str) -> bytes:
    with bundle.open("rb") as handle:
        assert handle.read(8) == b"BUNDLE\x01\x00"
        (length,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(length).decode("utf-8"))
        entry = header["sections"][name]
        handle.seek(16 + length + int(entry["offset"]))
        return handle.read(int(entry["length"]))


def decoder_logits(plan: bytes, ids) -> np.ndarray:
    """``[len(ids), vocab]`` float32 logits of the bundle decoder fed ``ids`` one at a time."""
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    token = torch.zeros((1,), dtype=torch.int32, device="cuda")
    position = torch.zeros((1,), dtype=torch.int32, device="cuda")
    logits = torch.empty(tuple(engine.get_tensor_shape("logits")), device="cuda")
    caches = {}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if name.startswith("past_"):
            shape = tuple(engine.get_tensor_shape(name))
            caches[name[5:]] = [torch.zeros(shape, device="cuda") for _ in range(2)]
    context.set_tensor_address("input_ids", token.data_ptr())
    context.set_tensor_address("position", position.data_ptr())
    context.set_tensor_address("logits", logits.data_ptr())
    stream = torch.cuda.Stream()
    result = []
    for step, value in enumerate(ids):
        token.fill_(int(value))
        position.fill_(step)
        for name, pair in caches.items():
            context.set_tensor_address("past_" + name, pair[step % 2].data_ptr())
            context.set_tensor_address("present_" + name, pair[1 - step % 2].data_ptr())
        torch.cuda.synchronize()
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        result.append(logits[0].cpu().numpy().copy())
    del context, engine
    return np.stack(result)


def compare(reference, actual) -> dict:
    """Mean KL(reference || actual) and top-1 agreement over the rows."""
    reference = np.asarray(reference, np.float64)
    actual = np.asarray(actual, np.float64)
    assert reference.shape == actual.shape, (reference.shape, actual.shape)
    assert np.isfinite(actual).all(), "decoder logits are not finite"
    p = reference - reference.max(-1, keepdims=True)
    q = actual - actual.max(-1, keepdims=True)
    log_p = p - np.log(np.exp(p).sum(-1, keepdims=True))
    log_q = q - np.log(np.exp(q).sum(-1, keepdims=True))
    kl = (np.exp(log_p) * (log_p - log_q)).sum(-1)
    top1 = reference.argmax(-1) == actual.argmax(-1)
    return dict(kl_mean=float(kl.mean()), top1=float(top1.mean()), tokens=len(kl))
