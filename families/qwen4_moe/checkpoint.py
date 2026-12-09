# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lazy, byte-preserving mmap access to sharded or single-file safetensors checkpoints."""

from __future__ import annotations

import json
import math
import mmap
from pathlib import Path
import struct

import ml_dtypes
import numpy as np

_DTYPES = {
    "F8_E4M3": ml_dtypes.float8_e4m3fn,
    "BF16": ml_dtypes.bfloat16,
    "F16": np.float16,
    "F32": np.float32,
    "U8": np.uint8,
    "I8": np.int8,
    "I32": np.int32,
    "I64": np.int64,
}


class SafetensorsCheckpoint:
    """Open each safetensors shard at most once and return zero-copy NumPy views."""

    def __init__(self, directory: Path, *, precision: str = "bf16"):
        if precision not in ("bf16", "fp16"):
            raise ValueError(f"Unsupported native Qwen4 precision: {precision}")
        self.weight_dtype = np.dtype(np.float16 if precision == "fp16" else ml_dtypes.bfloat16)
        self.directory = Path(directory)
        index_path = self.directory / "model.safetensors.index.json"
        single_path = self.directory / "model.safetensors"
        if index_path.is_file():
            raw = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = raw.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("Invalid model.safetensors.index.json weight_map")
            self.keys_to_files: dict[str, str] = {}
            for key, shard in weight_map.items():
                if (
                    not isinstance(key, str)
                    or not isinstance(shard, str)
                    or Path(shard).name != shard
                    or not shard.endswith(".safetensors")
                ):
                    raise ValueError(f"Invalid shard mapping for {key!r}: {shard!r}")
                self.keys_to_files[key] = shard
        elif single_path.is_file():
            header, _ = self._read_header(single_path)
            self.keys_to_files = {
                key: "model.safetensors" for key in header if key != "__metadata__"
            }
        else:
            raise ValueError(f"Missing safetensors checkpoint in {self.directory}")
        self._shards: dict[str, tuple[dict, mmap.mmap, int]] | None = None

    @staticmethod
    def _read_header(path: Path) -> tuple[dict, int]:
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError(f"Truncated safetensors shard: {path.name}")
            size = struct.unpack("<Q", prefix)[0]
            file_size = path.stat().st_size
            if not 0 < size <= min(100_000_000, file_size - 8):
                raise ValueError(f"Invalid safetensors header size in {path.name}")
            header = json.loads(stream.read(size).decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"Invalid safetensors header object in {path.name}")
        return header, 8 + size

    def __enter__(self) -> SafetensorsCheckpoint:
        if self._shards is not None:
            raise RuntimeError("Checkpoint is already open")
        self._shards = {}
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # Views retain their own mmap reference; drop only our cache dict.
        self._shards = None

    def has_key(self, key: str) -> bool:
        return key in self.keys_to_files

    def _shard(self, key: str) -> tuple[dict, mmap.mmap, int]:
        if self._shards is None:
            raise RuntimeError("Checkpoint must be entered as a context manager")
        if key not in self.keys_to_files:
            raise KeyError(f"Missing checkpoint tensor: {key}")
        name = self.keys_to_files[key]
        if name not in self._shards:
            path = self.directory / name
            if not path.is_file():
                raise ValueError(f"Missing checkpoint shard file: {name}")
            with path.open("rb") as stream:
                mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
            if len(mapping) < 8:
                mapping.close()
                raise ValueError(f"Truncated checkpoint shard: {name}")
            size = struct.unpack_from("<Q", mapping)[0]
            if not 0 < size <= min(100_000_000, len(mapping) - 8):
                mapping.close()
                raise ValueError(f"Invalid checkpoint shard header size: {name}")
            header = json.loads(mapping[8 : 8 + size].decode("utf-8"))
            self._shards[name] = (header, mapping, 8 + size)
        return self._shards[name]

    def array(self, key: str) -> np.ndarray:
        """Return a read-only NumPy view directly over the mmap."""
        header, mapping, start = self._shard(key)
        if key not in header:
            raise KeyError(f"Tensor {key!r} listed in index but absent from shard header")
        item = header[key]
        dtype_name = item.get("dtype")
        if dtype_name not in _DTYPES:
            raise ValueError(f"Unsupported tensor dtype {dtype_name!r} for {key}")
        dtype = np.dtype(_DTYPES[dtype_name]).newbyteorder("<")
        shape = tuple(item["shape"])
        first, end = item["data_offsets"]
        if (
            type(first) is not int
            or type(end) is not int
            or any(type(dim) is not int or dim < 0 for dim in shape)
            or not 0 <= first <= end <= len(mapping) - start
            or end - first != math.prod(shape) * dtype.itemsize
        ):
            raise ValueError(f"Invalid tensor extent for {key}")
        return np.ndarray(shape, dtype=dtype, buffer=mapping, offset=start + first)

    def tensor(self, key: str, dtype, shape: tuple[int, ...] | list[int]) -> np.ndarray:
        item = self.array(key)
        expected_dtype = np.dtype(dtype).newbyteorder("<")
        if item.dtype != expected_dtype or item.shape != tuple(shape):
            raise ValueError(
                f"Invalid checkpoint tensor {key}: expected {expected_dtype} {tuple(shape)}, "
                f"got {item.dtype} {item.shape}"
            )
        return item

    def bf16(self, key: str, shape: tuple[int, ...] | list[int], *, fp32: bool = False) -> np.ndarray:
        param = self.tensor(key, ml_dtypes.bfloat16, shape)
        if fp32:
            return np.ascontiguousarray(param.astype(np.float32))
        return np.ascontiguousarray(param, dtype=self.weight_dtype)
