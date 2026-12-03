# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Safetensors loading with strict header validation for GLM-Image."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

_ALLOWED_DTYPES = frozenset({"BF16", "F32", "F16"})


def _shard_paths(component_dir: Path) -> list[Path]:
    single_candidates = (
        component_dir / "model.safetensors",
        component_dir / "diffusion_pytorch_model.safetensors",
    )
    for candidate in single_candidates:
        if candidate.is_file():
            return [candidate]

    index_candidates = (
        component_dir / "model.safetensors.index.json",
        component_dir / "diffusion_pytorch_model.safetensors.index.json",
    )
    for index_path in index_candidates:
        if index_path.is_file():
            raw = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = raw.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"invalid weight_map in {index_path}")
            shards = sorted({component_dir / str(shard) for shard in weight_map.values()})
            for shard in shards:
                if not shard.is_file():
                    raise FileNotFoundError(f"missing safetensors shard {shard}")
            return shards

    raise FileNotFoundError(f"no safetensors weights found in {component_dir}")


_MAX_SAFETENSORS_HEADER_BYTES = 128 * 1024 * 1024


def _read_header(path: Path) -> dict[str, dict]:
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"truncated safetensors header in {path}")
    with path.open("rb") as handle:
        length_bytes = handle.read(8)
        if len(length_bytes) != 8:
            raise ValueError(f"truncated safetensors header in {path}")
        header_len = struct.unpack("<Q", length_bytes)[0]
        max_allowed = min(file_size - 8, _MAX_SAFETENSORS_HEADER_BYTES)
        if header_len == 0 or header_len > max_allowed:
            raise ValueError(
                f"invalid safetensors header length {header_len} in {path} (max {max_allowed})"
            )
        header_bytes = handle.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"truncated safetensors metadata in {path}")
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"invalid safetensors header in {path}")
    return {k: v for k, v in header.items() if k != "__metadata__"}


def inspect_headers(component_dir: Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Read tensor names, dtypes, and shapes from safetensors headers without loading data."""
    info: dict[str, tuple[str, tuple[int, ...]]] = {}
    for shard in _shard_paths(component_dir):
        for name, meta in _read_header(shard).items():
            if name in info:
                raise ValueError(f"duplicate tensor {name!r} across shards in {component_dir}")
            dtype = str(meta["dtype"])
            shape = tuple(int(dim) for dim in meta["shape"])
            if dtype not in _ALLOWED_DTYPES:
                raise ValueError(f"unsupported dtype {dtype!r} for tensor {name!r} in {shard}")
            info[name] = (dtype, shape)
    return info


def validate_expected_tensors(
    component_dir: Path, expected: dict[str, tuple[int, ...]]
) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Verify every required tensor name, dtype, and exact shape in the file headers before loading."""
    headers = inspect_headers(component_dir)
    for name, expected_shape in expected.items():
        if name not in headers:
            raise KeyError(f"{component_dir} is missing required tensor {name!r}")
        _, actual_shape = headers[name]
        if actual_shape != expected_shape:
            raise ValueError(
                f"tensor {name!r} in {component_dir} has shape {actual_shape}, expected {expected_shape}"
            )
    return headers


def load_safetensors(
    component_dir: Path,
    *,
    expected: dict[str, tuple[int, ...]],
) -> dict[str, np.ndarray]:
    """Validate headers against ``expected`` and load only those tensors into NumPy arrays.

    BF16 tensors are kept as ``ml_dtypes.bfloat16`` (no float32 expansion) so large
    checkpoints stay within host memory; FP32 tensors stay ``np.float32``.
    """
    validate_expected_tensors(component_dir, expected)
    import ml_dtypes
    from safetensors import safe_open

    wanted = set(expected.keys())
    loaded: dict[str, np.ndarray] = {}
    for shard in _shard_paths(component_dir):
        with safe_open(str(shard), framework="numpy") as reader:
            for name in reader.keys():
                if name not in wanted:
                    continue
                arr = reader.get_tensor(name)
                if arr.dtype == np.dtype("V2"):
                    arr = arr.view(ml_dtypes.bfloat16)
                elif arr.dtype not in (np.float32, np.float16, ml_dtypes.bfloat16):
                    raise ValueError(f"unexpected loaded dtype {arr.dtype} for {name!r}")
                if tuple(arr.shape) != expected[name]:
                    raise ValueError(
                        f"tensor {name!r} shape {arr.shape} != expected {expected[name]}"
                    )
                loaded[name] = np.ascontiguousarray(arr)
    missing = wanted - set(loaded.keys())
    if missing:
        raise KeyError(f"failed to load tensors {sorted(missing)[:5]} from {component_dir}")
    return loaded


def take(weights: dict[str, np.ndarray], name: str, shape: tuple[int, ...]) -> np.ndarray:
    if name not in weights:
        raise KeyError(f"missing weight {name!r}")
    arr = weights.pop(name)
    if tuple(arr.shape) != shape:
        raise ValueError(f"weight {name!r} has shape {arr.shape}, expected {shape}")
    return arr
