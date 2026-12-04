# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only memory-mapped safetensors reader with exact shape and dtype checks."""

from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path

import ml_dtypes
import numpy as np

_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": ml_dtypes.bfloat16}


def _reject_duplicate_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key in safetensors metadata: {key!r}")
        out[key] = value
    return out


class _Shard:
    def __init__(self, path: Path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing Aria checkpoint shard: {path}")
        file_size = path.stat().st_size
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError(f"Truncated safetensors header: {path}")
            (length,) = struct.unpack("<Q", prefix)
            if length == 0 or length > file_size - 8:
                raise ValueError(f"Invalid safetensors header length: {path}")
            header_bytes = stream.read(length)
            if len(header_bytes) != length:
                raise ValueError(f"Truncated safetensors metadata: {path}")
            self.header = json.loads(header_bytes, object_pairs_hook=_reject_duplicate_pairs)
            if not isinstance(self.header, dict):
                raise ValueError(f"Invalid safetensors header object: {path}")
            self.mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        self.offset = 8 + length
        self.payload_size = file_size - self.offset
        # Validate every tensor extent up front and reject overlapping payload byte ranges.
        extents: list[tuple[int, int, str]] = []
        for name, item in self.header.items():
            if name == "__metadata__":
                continue
            if not isinstance(item, dict):
                raise ValueError(f"Malformed safetensors entry for {name}")
            dtype_name = item.get("dtype")
            if dtype_name not in _DTYPES:
                raise ValueError(f"Unsupported Aria tensor dtype {dtype_name!r} for {name}")
            offsets = item.get("data_offsets")
            shape_raw = item.get("shape")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or any(type(v) is not int for v in offsets)
                or not isinstance(shape_raw, list)
                or any(type(n) is not int or n < 0 for n in shape_raw)
            ):
                raise ValueError(f"Malformed safetensors shape/offsets for {name}")
            begin, end = offsets
            expected_elements = 1
            for dim in shape_raw:
                expected_elements *= dim
            if (
                not 0 <= begin <= end <= self.payload_size
                or expected_elements * np.dtype(_DTYPES[dtype_name]).itemsize != end - begin
            ):
                raise ValueError(f"Invalid tensor extent for {name}")
            if end > begin:
                extents.append((begin, end, name))
        extents.sort()
        for prev, curr in zip(extents, extents[1:]):
            if curr[0] < prev[1]:
                raise ValueError(
                    f"Overlapping safetensors byte ranges for {prev[2]!r} and {curr[2]!r} in {path}"
                )

    def tensor(self, name: str) -> np.ndarray:
        item = self.header[name]
        if not isinstance(item, dict):
            raise ValueError(f"Malformed safetensors entry for {name}")
        dtype_name = item.get("dtype")
        if dtype_name not in _DTYPES:
            raise ValueError(f"Unsupported Aria tensor dtype {dtype_name!r} for {name}")
        dtype = np.dtype(_DTYPES[dtype_name])
        offsets = item.get("data_offsets")
        shape_raw = item.get("shape")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(v) is not int for v in offsets)
            or not isinstance(shape_raw, list)
            or any(type(n) is not int or n < 0 for n in shape_raw)
        ):
            raise ValueError(f"Malformed safetensors shape/offsets for {name}")
        begin, end = offsets
        shape = tuple(shape_raw)
        expected_elements = 1
        for dim in shape:
            expected_elements *= dim
        if not 0 <= begin <= end <= self.payload_size or expected_elements * dtype.itemsize != end - begin:
            raise ValueError(f"Invalid tensor extent for {name}")
        return np.ndarray(shape, dtype=dtype, buffer=self.mapping, offset=self.offset + begin)

    def close(self) -> None:
        if not self.mapping.closed:
            self.mapping.close()


class Checkpoint:
    """Exact tensor-name index over one Aria safetensors checkpoint directory."""

    def __init__(self, model_dir: str | Path):
        root = Path(model_dir)
        single = root / "model.safetensors"
        index_path = root / "model.safetensors.index.json"
        self._shards: list[_Shard] = []
        if single.is_file():
            shard = _Shard(single)
            self._shards.append(shard)
            self._index = {name: shard for name in shard.header if name != "__metadata__"}
        elif index_path.is_file():
            raw = json.loads(
                index_path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_pairs
            )
            weight_map = raw.get("weight_map") if isinstance(raw, dict) else None
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("model.safetensors.index.json has no weight_map")
            shards_by_name: dict[str, _Shard] = {}
            expected_by_shard: dict[str, set[str]] = {}
            for name, shard_name in weight_map.items():
                if not isinstance(shard_name, str) or "/" in shard_name or "\\" in shard_name:
                    raise ValueError(f"Invalid shard filename in weight_map: {shard_name!r}")
                expected_by_shard.setdefault(shard_name, set()).add(name)
            for shard_name in sorted(expected_by_shard):
                shard = _Shard(root / shard_name)
                shards_by_name[shard_name] = shard
                self._shards.append(shard)
                actual_names = {k for k in shard.header if k != "__metadata__"}
                expected_names = expected_by_shard[shard_name]
                missing = sorted(expected_names - actual_names)
                if missing:
                    raise ValueError(f"{shard_name} does not contain indexed tensor {missing[0]}")
                extra = sorted(actual_names - expected_names)
                if extra:
                    raise ValueError(
                        f"{shard_name} contains tensor(s) omitted from weight_map: {extra[:8]}"
                    )
            self._index = {name: shards_by_name[shard_name] for name, shard_name in weight_map.items()}
        else:
            raise FileNotFoundError(f"No safetensors checkpoint in {root}")
        self._used: set[str] = set()

    def __contains__(self, name: str) -> bool:
        return name in self._index

    def get(self, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
        """Return a zero-copy view of one tensor and verify its exact shape."""
        shard = self._index.get(name)
        if shard is None:
            raise KeyError(f"Aria checkpoint is missing tensor {name}")
        value = shard.tensor(name)
        if shape is not None and value.shape != tuple(shape):
            raise ValueError(f"Aria tensor {name} has shape {value.shape}, expected {tuple(shape)}")
        self._used.add(name)
        return value

    def acknowledge_optional(self, name: str, shape: tuple[int, ...]) -> None:
        """Validate an unused checkpoint tensor (such as post_layernorm) if present."""
        if name in self._index:
            self.get(name, shape)

    def unused(self) -> list[str]:
        return sorted(set(self._index) - self._used)

    def close(self) -> None:
        for shard in self._shards:
            shard.close()
        self._shards.clear()
