# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate JetMoE safetensors metadata and load weights in native storage."""

import re
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .config import read_json


SHARD_NAME = re.compile(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors\Z")
SUPPORTED_DTYPES = {"BF16", "F32"}


def validate_shard(reader, shapes: dict[str, tuple[int, ...]]) -> None:
    if set(reader.keys()) != shapes.keys():
        raise ValueError("JetMoE shard inventory differs from the expected tensor names")
    for name, shape in shapes.items():
        item = reader.get_slice(name)
        if item.get_dtype() not in SUPPORTED_DTYPES or tuple(item.get_shape()) != shape:
            raise ValueError(f"JetMoE tensor {name} must be BF16 or F32 with shape {shape}")


def load_weights(directory: Path, shapes: dict[str, tuple[int, ...]]) -> dict:
    import torch
    from safetensors import safe_open

    single = directory / "model.safetensors"
    index = directory / "model.safetensors.index.json"
    if single.is_file() and not index.exists():
        shards = {single.name: shapes}
    elif index.is_file():
        mapping = read_json(index).get("weight_map")
        if not isinstance(mapping, dict) or mapping.keys() != shapes.keys():
            raise ValueError("JetMoE weight_map differs from the expected tensor names")
        shards = defaultdict(dict)
        for tensor, filename in mapping.items():
            if not isinstance(filename, str) or SHARD_NAME.fullmatch(filename) is None:
                raise ValueError(f"Invalid JetMoE shard filename for {tensor}")
            shards[filename][tensor] = shapes[tensor]
    else:
        raise ValueError(
            "JetMoE checkpoint requires model.safetensors or model.safetensors.index.json"
        )

    with ExitStack() as stack:
        readers = {
            name: stack.enter_context(safe_open(directory / name, framework="pt", device="cpu"))
            for name in shards
        }
        for name, reader in readers.items():
            validate_shard(reader, shards[name])
        loaded = {}
        for name, tensors in shards.items():
            reader = readers[name]
            for tensor in tensors:
                raw = reader.get_tensor(tensor)
                if raw.dtype == torch.bfloat16:
                    # Keep raw BF16 bits as uint16 so TRT Weights preserve exact storage
                    # without requiring torch.uint16 (PyTorch >= 2.3).
                    loaded[tensor] = raw.contiguous().view(torch.int16).numpy().view(np.uint16)
                elif raw.dtype == torch.float32:
                    loaded[tensor] = raw.contiguous().numpy()
                else:
                    raise ValueError(f"Unsupported JetMoE tensor dtype for {tensor}: {raw.dtype}")
        return loaded
