# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate Nanbeige safetensors metadata and preserve native BF16 weight storage."""

import re
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

from .config import read_json


SHARD_NAME = re.compile(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors\Z")


def validate_shard(reader, shapes: dict[str, tuple[int, ...]]) -> None:
    if set(reader.keys()) != shapes.keys():
        raise ValueError("Nanbeige shard inventory differs from the expected tensor names")
    for name, shape in shapes.items():
        item = reader.get_slice(name)
        if item.get_dtype() != "BF16" or tuple(item.get_shape()) != shape:
            raise ValueError(f"Nanbeige tensor {name} must be BF16 with shape {shape}")


def load_weights(directory: Path, shapes: dict[str, tuple[int, ...]]) -> dict:
    import ml_dtypes
    import numpy as np
    from safetensors import safe_open

    bf16_dtype = np.dtype(ml_dtypes.bfloat16)
    single = directory / "model.safetensors"
    index = directory / "model.safetensors.index.json"
    if single.is_file() and not index.exists():
        shards = {single.name: shapes}
    else:
        mapping = read_json(index).get("weight_map")
        if not isinstance(mapping, dict) or mapping.keys() != shapes.keys():
            raise ValueError("Nanbeige weight_map differs from the expected tensor names")
        shards = defaultdict(dict)
        for tensor, filename in mapping.items():
            if not isinstance(filename, str) or SHARD_NAME.fullmatch(filename) is None:
                raise ValueError(f"Invalid Nanbeige shard filename for {tensor}")
            shards[filename][tensor] = shapes[tensor]

    with ExitStack() as stack:
        readers = {
            name: stack.enter_context(safe_open(directory / name, framework="numpy"))
            for name in shards
        }
        for name, reader in readers.items():
            validate_shard(reader, shards[name])

        weights = {}
        for name, tensors in shards.items():
            for tensor in tensors:
                loaded = readers[name].get_tensor(tensor)
                if loaded.dtype != bf16_dtype:
                    raise ValueError(f"Nanbeige tensor {tensor} must load as BF16")
                weights[tensor] = np.ascontiguousarray(loaded.view(np.uint16))
        return weights
