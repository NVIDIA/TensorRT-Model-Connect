# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Header-validated on-demand BF16 safetensors loader for Llama 4."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import os

import numpy as np
from safetensors import safe_open

from .config import Llama4Config, open_checkpoint_fd, read_checkpoint_json


def _open_safetensors_verified(root: Path, filename: str, framework: str) -> Any:
    fd = open_checkpoint_fd(root, filename, required=True)
    assert fd is not None
    try:
        return safe_open(f"/proc/self/fd/{fd}", framework=framework)
    finally:
        os.close(fd)


class CheckpointWeights:
    """Validate every expected tensor header up front and load raw BF16 bytes on demand.

    Uses ``framework="pt"`` when PyTorch is available so safetensors returns zero-copy
    mmap-backed tensors viewed as contiguous ``uint16`` BF16 bit patterns, avoiding
    slow element-wise copies on multi-hundred-GiB checkpoints.
    """

    def __init__(self, root: Path, config: Llama4Config) -> None:
        self._root = Path(root)
        try:
            import torch as _torch

            self._torch: Any = _torch
            framework = "pt"
        except ImportError:
            self._torch = None
            framework = "numpy"

        expected_shapes = config.weight_shapes()
        index = read_checkpoint_json(self._root, "model.safetensors.index.json", required=False)

        shard_map: dict[str, str] = {}
        expected_by_shard: dict[str, set[str]] = {}
        readers: dict[str, Any] = {}
        if index is not None:
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("Invalid Llama 4 model.safetensors.index.json weight_map")
            for tensor_name, shard_name in weight_map.items():
                if not isinstance(shard_name, str):
                    raise ValueError(f"Unsafe Llama 4 shard path: {shard_name!r}")
                shard_map[tensor_name] = shard_name
                expected_by_shard.setdefault(shard_name, set()).add(tensor_name)
            for shard_name, declared_keys in expected_by_shard.items():
                reader = _open_safetensors_verified(self._root, shard_name, framework)
                actual_keys = set(reader.keys())
                if actual_keys != declared_keys:
                    raise ValueError(f"Llama 4 shard {shard_name} keys differ from weight index")
                readers[shard_name] = reader
        else:
            single_fd = open_checkpoint_fd(self._root, "model.safetensors", required=False)
            if single_fd is None:
                raise ValueError(
                    "Llama 4 checkpoint must contain model.safetensors.index.json or model.safetensors"
                )
            try:
                reader = safe_open(f"/proc/self/fd/{single_fd}", framework=framework)
            finally:
                os.close(single_fd)
            keys = set(reader.keys())
            for tensor_name in keys:
                shard_map[tensor_name] = "model.safetensors"
            readers["model.safetensors"] = reader

        extra_keys = set(shard_map) - set(expected_shapes)
        if extra_keys:
            sample = ", ".join(sorted(extra_keys)[:5])
            raise ValueError(f"Unexpected Llama 4 checkpoint tensors: {sample}")

        self._readers: dict[str, Any] = {}
        for name, expected_shape in expected_shapes.items():
            shard_name = shard_map.get(name)
            if shard_name is None:
                raise ValueError(f"Missing Llama 4 checkpoint tensor: {name}")
            reader = readers[shard_name]
            header = reader.get_slice(name)
            actual_shape = tuple(header.get_shape())
            actual_dtype = header.get_dtype()
            if actual_shape != expected_shape:
                raise ValueError(
                    f"Llama 4 tensor {name} has shape {actual_shape}, expected {expected_shape}"
                )
            if actual_dtype != "BF16":
                raise ValueError(f"Llama 4 tensor {name} has dtype {actual_dtype}, expected BF16")
            self._readers[name] = reader

    def __call__(self, name: str) -> np.ndarray:
        if self._torch is not None:
            tensor = self._readers[name].get_tensor(name)
            return tensor.contiguous().view(self._torch.int16).numpy().view(np.uint16)
        import ml_dtypes

        tensor = self._readers[name].get_tensor(name)
        return np.ascontiguousarray(tensor, dtype=np.dtype(ml_dtypes.bfloat16)).view(np.uint16)
