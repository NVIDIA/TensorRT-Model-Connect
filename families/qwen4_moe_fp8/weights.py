# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the Qwen4 FP8 checkpoint while retaining its packed storage."""

from bisect import bisect_right
from collections import defaultdict
from itertools import accumulate
import json
import math
import mmap
from pathlib import Path
import re
import struct

import ml_dtypes
import numpy as np


_FP8 = np.dtype(ml_dtypes.float8_e4m3fn)
_BF16 = np.dtype(ml_dtypes.bfloat16).newbyteorder("<")
_FP32 = np.dtype("<f4")
_DTYPES = {"F8_E4M3": _FP8, "BF16": _BF16, "F32": _FP32, "I64": np.dtype("<i8")}
_SHARD_NAME = re.compile(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors")
_HEADER_MAX = 16 * 1024 * 1024
_BLOCK = 128


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_extent(name, info):
    if not isinstance(info, dict):
        raise ValueError(f"Invalid tensor metadata: {name}")
    shape = info.get("shape")
    offsets = info.get("data_offsets")
    dtype_name = info.get("dtype")
    if (
        not isinstance(shape, list)
        or any(type(dimension) is not int or dimension <= 0 for dimension in shape)
        or not isinstance(offsets, list)
        or len(offsets) != 2
        or any(type(offset) is not int or offset < 0 for offset in offsets)
        or not isinstance(dtype_name, str)
        or dtype_name not in _DTYPES
    ):
        raise ValueError(f"Invalid tensor metadata: {name}")
    dtype = _DTYPES[dtype_name]
    start, end = offsets
    if end - start != math.prod(shape) * dtype.itemsize:
        raise ValueError(f"Invalid tensor extent: {name}")
    return start, end, dtype, tuple(shape)


class Checkpoint:
    """Expose verified, read-only weight views backed by the safetensors mmap."""

    def __init__(self, directory):
        self._directory = Path(directory)
        path = self._directory / "model.safetensors.index.json"
        index = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
        files = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(files, dict) or not files:
            raise ValueError("Expected a nonempty checkpoint weight map")
        self._files = files
        self._names_by_shard = defaultdict(set)
        for name, shard in files.items():
            if not isinstance(shard, str) or _SHARD_NAME.fullmatch(shard) is None:
                raise ValueError(f"Invalid checkpoint shard name for {name}")
            self._names_by_shard[shard].add(name)
        self._shards = None

    def __enter__(self):
        if self._shards is not None:
            raise RuntimeError("Checkpoint is already open")
        self._shards = {}
        return self

    def __exit__(self, *exc):
        # NumPy retains its mapping as the base object of each live view.
        self._shards = None

    def _open_shard(self, shard):
        with (self._directory / shard).open("rb") as stream:
            size_data = stream.read(8)
            if len(size_data) != 8:
                raise ValueError(f"Truncated checkpoint shard: {shard}")
            (header_size,) = struct.unpack("<Q", size_data)
            if not 0 < header_size <= _HEADER_MAX:
                raise ValueError(f"Invalid checkpoint header size: {shard}")
            header_data = stream.read(header_size)
            if len(header_data) != header_size:
                raise ValueError(f"Truncated checkpoint header: {shard}")
            header = json.loads(header_data, object_pairs_hook=_unique_object)
            if not isinstance(header, dict):
                raise ValueError(f"Expected checkpoint header object: {shard}")
            extents = {
                name: _read_extent(name, info)
                for name, info in header.items()
                if name != "__metadata__"
            }
            if extents.keys() != self._names_by_shard[shard]:
                raise ValueError(f"Checkpoint index does not match shard contents: {shard}")
            mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        offset = 0
        for start, end, _, _ in sorted(extents.values(), key=lambda extent: extent[0]):
            if start != offset:
                raise ValueError(f"Checkpoint tensor data must be contiguous: {shard}")
            offset = end
        data_start = 8 + header_size
        if offset != len(mapping) - data_start:
            raise ValueError(f"Checkpoint tensor payload size does not match its header: {shard}")
        return extents, mapping, data_start

    def array(self, name):
        if self._shards is None:
            raise RuntimeError("Checkpoint is closed")
        if name not in self._files:
            raise ValueError(f"Required checkpoint weight is missing: {name}")
        shard = self._files[name]
        if shard not in self._shards:
            self._shards[shard] = self._open_shard(shard)
        extents, mapping, data_start = self._shards[shard]
        start, _, dtype, shape = extents[name]
        return np.ndarray(shape, dtype=dtype, buffer=mapping, offset=data_start + start)

    def tensor(self, name, dtype, shape):
        values = self.array(name)
        if values.shape != shape or values.dtype != dtype:
            raise ValueError(
                f"Expected {dtype} {shape} for {name}, got {values.dtype} {values.shape}"
            )
        return values


def _validate_scales(scales, name, maximum=np.finfo(np.float32).max):
    if not (
        np.isfinite(scales).all() and np.all(scales > 0) and np.all(scales <= float(maximum) / 448)
    ):
        raise ValueError(
            f"FP8 dequantization scales must be positive and finite in the destination: {name}"
        )


def checked_fp8_bytes(values, name):
    packed = values.view(np.uint8)
    if np.any((packed & 127) == 127):
        raise ValueError(f"FP8 weights must be finite: {name}")
    return packed


class BlockWeight:
    """Packed E4M3 values with one FP32 multiplier per 128×128 block."""

    def __init__(self, checkpoint, name, scale_name, shape):
        rows, columns = shape
        if rows % _BLOCK or columns % _BLOCK:
            raise ValueError(f"FP8 matrix dimensions must be divisible by {_BLOCK}: {name}")
        self.values = checkpoint.tensor(name, _FP8, shape)
        checked_fp8_bytes(self.values, name)
        self.scales = checkpoint.tensor(scale_name, _FP32, (rows // _BLOCK, columns // _BLOCK))
        _validate_scales(self.scales, scale_name)

    def dequantize(self):
        height, width = self.scales.shape
        values = self.values.astype(np.float32).reshape(height, _BLOCK, width, _BLOCK)
        return (values * self.scales[:, None, :, None]).reshape(self.values.shape)


class NgramTable:
    """Select the PLE embedding rows from packed shards before scaling them."""

    def __init__(self, checkpoint, name, shard_count, rows, width):
        scale_name = f"{name}.weight_scale"
        scale = checkpoint.tensor(scale_name, _BF16, (1,)).astype(np.float32)
        _validate_scales(scale, scale_name, ml_dtypes.finfo(ml_dtypes.bfloat16).max)
        self.scale = scale[0]
        self.shards = tuple(
            checkpoint.array(f"{name}.shard_{i}.weight") for i in range(shard_count)
        )
        if any(
            table.ndim != 2 or table.shape[1] != width or table.dtype != _FP8
            for table in self.shards
        ):
            raise ValueError("Invalid packed n-gram embedding shards")
        self.ends = tuple(accumulate(table.shape[0] for table in self.shards))
        if not self.ends or self.ends[-1] != rows:
            raise ValueError("Packed n-gram table row count does not match the configuration")
        self.width = width

    def gather(self, indices):
        indices = np.asarray(indices)
        if (
            indices.dtype.kind not in ("i", "u")
            or np.any(indices < 0)
            or np.any(indices >= self.ends[-1])
        ):
            raise ValueError("Invalid n-gram embedding row index")
        output = np.empty((indices.size, self.width), np.float32)
        for index, row in enumerate(indices.flat):
            shard = bisect_right(self.ends, row)
            start = self.ends[shard - 1] if shard else 0
            values = self.shards[shard][int(row) - start]
            checked_fp8_bytes(values, "n-gram embedding row")
            output[index] = values.astype(np.float32) * self.scale
        return output.reshape((*indices.shape, self.width))
