# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Header-validated on-demand BF16 safetensors loader for Llama 4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from .config import Llama4Config, read_json


def _resolve_shard_path(root: Path, filename: str) -> Path:
    if (
        not isinstance(filename, str)
        or not filename
        or filename in (".", "..")
        or "/" in filename
        or "\\" in filename
        or Path(filename).name != filename
    ):
        raise ValueError(f"Unsafe Llama 4 shard path: {filename!r}")
    candidate = root / filename
    if not candidate.is_file():
        raise ValueError(f"Missing Llama 4 safetensors shard: {filename!r}")
    return candidate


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
        index_path = self._root / "model.safetensors.index.json"
        single_path = self._root / "model.safetensors"

        shard_map: dict[str, Path] = {}
        expected_by_shard: dict[Path, set[str]] = {}
        if index_path.is_file():
            index = read_json(index_path)
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("Invalid Llama 4 model.safetensors.index.json weight_map")
            for tensor_name, shard_name in weight_map.items():
                shard_path = _resolve_shard_path(self._root, shard_name)
                shard_map[tensor_name] = shard_path
                expected_by_shard.setdefault(shard_path, set()).add(tensor_name)
        elif single_path.is_file():
            resolved = single_path
            reader = safe_open(resolved, framework=framework)
            keys = set(reader.keys())
            for tensor_name in keys:
                shard_map[tensor_name] = resolved
            expected_by_shard[resolved] = keys
        else:
            raise ValueError(
                "Llama 4 checkpoint must contain model.safetensors.index.json or model.safetensors"
            )

        readers: dict[Path, Any] = {}
        for shard_path, declared_keys in expected_by_shard.items():
            reader = safe_open(shard_path, framework=framework)
            actual_keys = set(reader.keys())
            if actual_keys != declared_keys:
                raise ValueError(f"Llama 4 shard {shard_path.name} keys differ from weight index")
            readers[shard_path] = reader

        extra_keys = set(shard_map) - set(expected_shapes)
        if extra_keys:
            sample = ", ".join(sorted(extra_keys)[:5])
            raise ValueError(f"Unexpected Llama 4 checkpoint tensors: {sample}")

        self._readers: dict[str, Any] = {}
        for name, expected_shape in expected_shapes.items():
            shard_path = shard_map.get(name)
            if shard_path is None:
                raise ValueError(f"Missing Llama 4 checkpoint tensor: {name}")
            reader = readers[shard_path]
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
        tensor = self._readers[name].get_tensor(name)
        if self._torch is not None:
            return tensor.contiguous().view(self._torch.uint16).numpy()
        import ml_dtypes

        return np.ascontiguousarray(tensor, dtype=np.dtype(ml_dtypes.bfloat16)).view(np.uint16)
