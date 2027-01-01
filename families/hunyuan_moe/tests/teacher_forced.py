# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced log-probabilities of a Hunyuan bundle, scored against Transformers BF16.

The bundle's plans run layer by layer over every sequence, as the native runtime does for
one prefix, and the head scores every position.
"""

import json
import struct

import tensorrt as trt
import torch

from tensorrt_model_connect.bundle_writer import BUNDLE_MAGIC
from families.hunyuan_moe.tests.math_check import execute


def _sections(path):
    with open(path, "rb") as source:
        assert source.read(len(BUNDLE_MAGIC)) == BUNDLE_MAGIC
        (size,) = struct.unpack("<Q", source.read(8))
        header = json.loads(source.read(size))
    start = len(BUNDLE_MAGIC) + 8 + size
    return {k: (start + v["offset"], v["length"]) for k, v in header["sections"].items()}


def _engine(runtime, path, entry):
    with open(path, "rb") as source:
        source.seek(entry[0])
        engine = runtime.deserialize_cuda_engine(source.read(entry[1]))
    assert engine
    return engine, engine.create_execution_context()


def log_probs(bundle, sequences):
    """Log-probabilities ``[len(sequence), vocab]`` of every position of every sequence."""
    sections = _sections(bundle)
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = _engine(runtime, bundle, sections["embedding.plan"])
    hidden = [
        execute(*engine, dict(input_ids=torch.tensor([ids], dtype=torch.int32)))["hidden"]
        for ids in sequences
    ]
    del engine
    unit = torch.ones((1, 1, 1), dtype=torch.float32)
    for layer in range(32):
        engine = _engine(runtime, bundle, sections[f"decoder_{layer}.plan"])
        updated = []
        for ids, value in zip(sequences, hidden):
            n = len(ids)
            mask = torch.full((1, 1, n, n), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16)
            inputs = dict(
                hidden=value,
                positions=torch.arange(n, dtype=torch.int32).reshape(1, -1),
                attention_bias=mask.triu(1),
                projection_unit=unit,
            )
            updated.append(execute(*engine, inputs)["next_hidden"])
        hidden = updated
        del engine
    engine = _engine(runtime, bundle, sections["head.plan"])
    result = []
    for value in hidden:
        logits = [
            execute(*engine, dict(hidden=value[:, i : i + 1]))["logits"][0, 0]
            for i in range(value.shape[1])
        ]
        result.append(torch.log_softmax(torch.stack(logits).float(), -1))
    del engine
    return result


def scores(reference, engine):
    """Per-position KL(reference || engine), top-1 agreement and whether all are finite."""
    finite = bool(torch.isfinite(engine).all())
    p = reference.float()
    kl = (p.exp() * (p - engine)).sum(-1)
    agree = p.argmax(-1) == engine.argmax(-1)
    return kl.tolist(), agree.tolist(), finite
