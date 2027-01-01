# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced scoring of a bundle's plans against Transformers BF16 logits."""

import json
import struct

import numpy as np

IMAGE_TOKEN = 151363
LAYERS = 46


def read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def positions(ids):
    """The native runtime's image indices and 3-axis rotary positions of a token sequence."""
    coordinates = np.zeros((3, len(ids)), np.int32)
    image_indices = np.zeros((len(ids),), np.int32)
    position, i = 0, 0
    while i < len(ids):
        if ids[i] == IMAGE_TOKEN:
            for j in range(64):
                image_indices[i + j] = j
                coordinates[:, i + j] = (position, position + j // 8, position + j % 8)
            position += 8
            i += 64
        else:
            coordinates[:, i] = position
            position += 1
            i += 1
    return coordinates, image_indices


def _execute(context, engine, inputs, stream):
    import tensorrt as trt
    import torch

    dtypes = {trt.float32: torch.float32, trt.bfloat16: torch.bfloat16, trt.int32: torch.int32}
    for name, value in inputs.items():
        assert context.set_input_shape(name, tuple(value.shape))
        assert context.set_tensor_address(name, value.data_ptr())
    outputs = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) != trt.TensorIOMode.OUTPUT:
            continue
        value = torch.empty(
            tuple(context.get_tensor_shape(name)),
            device="cuda",
            dtype=dtypes[engine.get_tensor_dtype(name)],
        )
        assert context.set_tensor_address(name, value.data_ptr())
        outputs[name] = value
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return outputs


def engine_logits(bundle, references):
    """Engine logits at every scored position of each reference, one plan loaded at a time.

    Each reference holds the token ``ids`` (prompt plus the Transformers greedy tokens), the
    first generated position ``start`` and the processor's ``pixels``.
    """
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    stream = torch.cuda.Stream()

    def load(name):
        engine = runtime.deserialize_cuda_engine(read_section(bundle, name))
        return engine, engine.create_execution_context()

    engine, context = load("vision.plan")
    features = [
        _execute(context, engine, {"pixel_values": r["pixels"].float().cuda()}, stream)[
            "image_features"
        ]
        for r in references
    ]
    engine, context = load("embedding.plan")
    hidden, rotary, masks = [], [], []
    for reference, feature in zip(references, features):
        ids = reference["ids"][:-1]
        coordinates, image_indices = positions(ids)
        inputs = {
            "input_ids": torch.tensor([ids], dtype=torch.int32, device="cuda"),
            "image_indices": torch.from_numpy(image_indices[None]).cuda(),
            "image_features": feature.contiguous(),
        }
        hidden.append(_execute(context, engine, inputs, stream)["hidden"])
        rotary.append(torch.from_numpy(coordinates).cuda())
        mask = torch.full((len(ids), len(ids)), torch.finfo(torch.bfloat16).min).triu(1)
        masks.append(mask.to(torch.bfloat16).view(1, 1, len(ids), len(ids)).cuda())
    for layer in range(LAYERS):
        engine, context = load(f"decoder_{layer}.plan")
        hidden = [
            _execute(context, engine, {"hidden": h, "positions": p, "attention_bias": m}, stream)[
                "next_hidden"
            ]
            for h, p, m in zip(hidden, rotary, masks)
        ]
    engine, context = load("head.plan")
    result = []
    for reference, value in zip(references, hidden):
        rows = [
            _execute(context, engine, {"hidden": value[:, p : p + 1].contiguous()}, stream)[
                "logits"
            ]
            .view(-1)
            .float()
            .cpu()
            for p in range(reference["start"] - 1, len(reference["ids"]) - 1)
        ]
        result.append(torch.stack(rows))
    del engine, context
    torch.cuda.empty_cache()
    return result


def scores(expected, actual):
    """Per step: top-1 agreement and KL(reference || engine) over the reference vocabulary."""
    import torch

    agree = (actual.argmax(-1) == expected.argmax(-1)).tolist()
    target = torch.log_softmax(expected.double(), -1)
    kl = (target.exp() * (target - torch.log_softmax(actual.double(), -1))).sum(-1)
    return agree, kl.tolist(), bool(torch.isfinite(actual).all())
