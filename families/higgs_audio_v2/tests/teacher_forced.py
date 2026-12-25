# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced decoder comparison of a bundle against the float32 reference logits.

A 16-bit or quantized decoder does not reproduce the float32 greedy codes exactly, so its
E2E case feeds the reference codes back step by step, exactly as the native loop feeds its own
codes, and compares the decoder logits with the reference logits of each step.
"""

import json
from pathlib import Path
import struct

import numpy as np

AUDIO_TOKEN, DELAY_TOKEN, END_TOKEN = 128016, 128014, 128009
STREAM_BOS, STREAM_EOS = 1024, 1025
CAPACITY, CHANNELS, VOCAB = 512, 8, 1026


def read_section(bundle: Path, name: str) -> bytes:
    with bundle.open("rb") as handle:
        assert handle.read(8) == b"BUNDLE\x01\x00"
        (length,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(length).decode("utf-8"))
        entry = header["sections"][name]
        handle.seek(16 + length + int(entry["offset"]))
        return handle.read(int(entry["length"]))


def forced_steps(prompt_ids, codes):
    """Decoder inputs ``(ids, audio rows, prompt length)`` of each step of the native loop when
    step ``s`` emits ``codes[s]``."""
    ids, generated = list(prompt_ids), []
    for row in codes:
        yield list(ids), [list(r) for r in generated], len(ids) - len(generated)
        row = [int(value) for value in row]
        generated.append(row)
        any_eos = STREAM_EOS in row
        all_eos = all(value == STREAM_EOS for value in row)
        delayed = any_eos or ids[-1] == DELAY_TOKEN
        ids.append(END_TOKEN if all_eos else DELAY_TOKEN if delayed else AUDIO_TOKEN)
        if all_eos:
            break


def decoder_logits(plan: bytes, prompt_ids, codes) -> np.ndarray:
    """``[steps, 8, 1026]`` float32 logits of the bundle decoder along ``codes``."""
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    ids = torch.zeros((1, CAPACITY), dtype=torch.int32, device="cuda")
    audio = torch.full((1, CAPACITY, CHANNELS), STREAM_BOS, dtype=torch.int32, device="cuda")
    last = torch.zeros((1,), dtype=torch.int32, device="cuda")
    logits = torch.empty((1, CHANNELS, VOCAB), dtype=torch.float32, device="cuda")
    for name, tensor in (
        ("input_ids", ids),
        ("audio_ids", audio),
        ("last_index", last),
        ("logits", logits),
    ):
        context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.Stream()
    result = []
    for step_ids, rows, prompt_length in forced_steps(prompt_ids, codes):
        ids.zero_()
        ids[0, : len(step_ids)] = torch.tensor(step_ids, dtype=torch.int32)
        audio.fill_(STREAM_BOS)
        if rows:
            audio[0, prompt_length : prompt_length + len(rows)] = torch.tensor(
                rows, dtype=torch.int32
            )
        last.fill_(len(step_ids) - 1)
        torch.cuda.synchronize()
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        result.append(logits[0].cpu().numpy().copy())
    del context, engine
    return np.stack(result)


def compare(reference, actual, codes) -> dict:
    """Mean KL(reference || actual) and top-1 agreement over the freely chosen codes.

    The native loop forces the BOS frame of codebook ``c`` for steps ``<= c`` and the EOS
    delay pattern; those codes ignore the logits and are left out.
    """
    reference = np.asarray(reference, np.float64)
    actual = np.asarray(actual, np.float64)
    assert reference.shape == actual.shape, (reference.shape, actual.shape)
    assert np.isfinite(actual).all(), "decoder logits are not finite"
    kl, top1 = [], []
    for step in range(reference.shape[0]):
        for channel in range(CHANNELS):
            if step <= channel or codes[step][channel] in (STREAM_BOS, STREAM_EOS):
                continue
            p = reference[step, channel] - reference[step, channel].max()
            q = actual[step, channel] - actual[step, channel].max()
            log_p = p - np.log(np.exp(p).sum())
            log_q = q - np.log(np.exp(q).sum())
            kl.append(float((np.exp(log_p) * (log_p - log_q)).sum()))
            top1.append(int(np.argmax(p) == np.argmax(q)))
    return dict(kl_mean=float(np.mean(kl)), top1=float(np.mean(top1)), codes=len(kl))
