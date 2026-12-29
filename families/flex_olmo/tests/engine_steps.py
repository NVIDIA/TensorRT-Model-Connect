# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drive the FlexOlmo block engines one token at a time, like the native runtime."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np


def read_bundle(bundle: Path) -> tuple[dict[str, bytes], np.ndarray]:
    """The block and head plans of a bundle (in layer order) and its FP32 embedding table."""
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        sections = json.loads(built.read(header_size))["sections"]

        def read(name):
            built.seek(16 + header_size + sections[name]["offset"])
            return built.read(sections[name]["length"])

        runtime = json.loads(read("runtime.json"))
        plans = {
            f"block_{index}.plan": read(f"block_{index}.plan")
            for index in range(runtime["num_layers"])
        }
        plans["head.plan"] = read("head.plan")
        embedding = np.frombuffer(read("embeddings.f32"), dtype="<f4").reshape(
            runtime["vocab_size"], runtime["width"]
        )
    return plans, embedding


def teacher_forced_logits(
    plans: dict[str, bytes], embedding: np.ndarray, sequences: list[list[int]]
):
    """Logits rows of every position of every sequence, each fed from a zeroed cache.

    ``plans`` holds ``block_N.plan`` and ``head.plan``; it is emptied while the engines load.
    Between steps the ``present`` row of the current position is copied into ``past``, as the
    native runtime does.
    """
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    position = torch.zeros(1, dtype=torch.int32, device="cuda")
    stages = []
    names = sorted(
        (name for name in plans if name.startswith("block_")), key=lambda name: int(name[6:-5])
    )
    for name in [*names, "head.plan"]:
        engine = runtime.deserialize_cuda_engine(plans.pop(name))
        context = engine.create_execution_context()
        tensors = {}
        for index in range(engine.num_io_tensors):
            tensor = engine.get_tensor_name(index)
            if tensor == "position":
                tensors[tensor] = position
            else:
                assert engine.get_tensor_dtype(tensor) == trt.float32
                tensors[tensor] = torch.zeros(tuple(engine.get_tensor_shape(tensor)), device="cuda")
            context.set_tensor_address(tensor, tensors[tensor].data_ptr())
        stages.append((engine, context, tensors))
    table = torch.from_numpy(np.ascontiguousarray(embedding))
    # A non-default stream, like the native runtime (the default stream adds a sync per enqueue).
    stream = torch.cuda.Stream()
    result = []
    with torch.cuda.stream(stream):
        for tokens in sequences:
            for _, _, tensors in stages[:-1]:
                tensors["past_key"].zero_()
                tensors["past_value"].zero_()
            rows = []
            for step, token in enumerate(tokens):
                position.fill_(step)
                hidden = table[token : token + 1].cuda()
                for _, context, tensors in stages:
                    tensors["hidden"].copy_(hidden)
                    assert context.execute_async_v3(stream.cuda_stream)
                    if "present_key" in tensors:
                        tensors["past_key"][step].copy_(tensors["present_key"][step])
                        tensors["past_value"][step].copy_(tensors["present_value"][step])
                        hidden = tensors["next_hidden"]
                rows.append(stages[-1][2]["logits"][0].clone())
            stream.synchronize()
            result.append(torch.stack(rows).cpu())
    del stages
    torch.cuda.empty_cache()
    return result
