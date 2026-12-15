# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Memory-mapped safetensors reader for Inkling 2 Loop checkpoints."""

from __future__ import annotations

import json
import mmap
from pathlib import Path
import struct
from typing import Any

import ml_dtypes
import numpy as np

from .config import load_json_strict, resolve_contained_checkpoint_file

BF16 = np.dtype(ml_dtypes.bfloat16)
FP8_E4M3 = np.dtype(ml_dtypes.float8_e4m3fn)

_DTYPE_MAP: dict[str, tuple[np.dtype, int]] = {
    "BF16": (BF16, 2),
    "F32": (np.dtype(np.float32), 4),
    "F16": (np.dtype(np.float16), 2),
    "U8": (np.dtype(np.uint8), 1),
    "F8_E4M3": (FP8_E4M3, 1),
}


def _validate_shard_filename(name: Any, index_path: Path) -> str:
    if type(name) is not str or not name:
        raise ValueError(f"Invalid non-string shard name {name!r} in {index_path}")
    if (
        "/" in name
        or "\\" in name
        or "\x00" in name
        or Path(name).is_absolute()
        or Path(name).name != name
        or name in (".", "..")
        or not name.endswith(".safetensors")
    ):
        raise ValueError(f"Unsafe or non-safetensors shard filename {name!r} in {index_path}")
    return name


def _discover_shards(model_dir: Path) -> tuple[list[tuple[str, Path]], dict[str, str] | None]:
    index_path = resolve_contained_checkpoint_file(model_dir, "model.safetensors.index.json")
    if index_path is not None:
        index = load_json_strict(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid weight_map in {index_path}")
        validated_map: dict[str, str] = {}
        for tensor_name, shard_name in weight_map.items():
            if type(tensor_name) is not str or not tensor_name:
                raise ValueError(f"Invalid tensor name {tensor_name!r} in {index_path}")
            validated_map[tensor_name] = _validate_shard_filename(shard_name, index_path)
        names = sorted(set(validated_map.values()))
        shards: list[tuple[str, Path]] = []
        for name in names:
            resolved = resolve_contained_checkpoint_file(model_dir, name)
            if resolved is None:
                raise ValueError(
                    f"Missing safetensors shard referenced by index: {model_dir / name}"
                )
            shards.append((name, resolved))
        return shards, validated_map

    single = resolve_contained_checkpoint_file(model_dir, "model.safetensors")
    if single is not None:
        return [("model.safetensors", single)], None

    raw_shards = sorted(model_dir.glob("model-*-of-*.safetensors"))
    if raw_shards:
        shards = []
        for shard in raw_shards:
            resolved = resolve_contained_checkpoint_file(model_dir, shard.name)
            if resolved is not None:
                shards.append((shard.name, resolved))
        if shards:
            return shards, None

    raise ValueError(f"No model safetensors shards found in {model_dir}")


_MAX_HEADER_BYTES = 100 * 1024 * 1024


def _strict_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key in safetensors header: {k!r}")
        out[k] = v
    return out


class SafetensorsCheckpoint:
    """Zero-copy mmap reader over model safetensors shards with strict usage tracking."""

    def __init__(self, model_dir: Path) -> None:
        self._files: list[Any] = []
        self._mmaps: list[mmap.mmap] = []
        self._entries: dict[str, tuple[int, int, str, tuple[int, ...], int, int]] = {}
        self._used: set[str] = set()

        shards, expected_shard_by_tensor = _discover_shards(model_dir)
        actual_shard_by_tensor: dict[str, str] = {}

        for shard_idx, (shard_name, path) in enumerate(shards):
            f = path.open("rb")
            self._files.append(f)
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._mmaps.append(mm)
            if len(mm) < 8:
                raise ValueError(f"Truncated safetensors file: {shard_name}")
            header_len = struct.unpack("<Q", mm[:8])[0]
            if header_len == 0 or header_len > _MAX_HEADER_BYTES:
                raise ValueError(f"Invalid safetensors header length {header_len} in {shard_name}")
            data_start = 8 + header_len
            if data_start > len(mm):
                raise ValueError(f"Corrupt safetensors header length in {shard_name}")
            header = json.loads(
                mm[8:data_start].decode("utf-8"), object_pairs_hook=_strict_pairs_hook
            )
            if not isinstance(header, dict):
                raise ValueError(f"Invalid safetensors header in {shard_name}")
            spans: list[tuple[int, int, str]] = []
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                if name in self._entries:
                    raise ValueError(f"Duplicate tensor {name!r} across shards")
                if expected_shard_by_tensor is not None:
                    declared = expected_shard_by_tensor.get(name)
                    if declared is None:
                        raise ValueError(
                            f"Tensor {name!r} in shard {shard_name!r} is missing from "
                            f"model.safetensors.index.json"
                        )
                    if declared != shard_name:
                        raise ValueError(
                            f"Tensor {name!r} found in shard {shard_name!r}, "
                            f"but index maps it to {declared!r}"
                        )
                if not isinstance(meta, dict):
                    raise ValueError(f"Invalid tensor metadata for {name!r} in {shard_name}")
                dtype_tag = meta.get("dtype")
                raw_shape = meta.get("shape")
                raw_offsets = meta.get("data_offsets")
                if not isinstance(dtype_tag, str):
                    raise ValueError(f"Invalid dtype for tensor {name!r} in {shard_name}")
                if not isinstance(raw_shape, list) or not all(
                    type(d) is int and d >= 0 for d in raw_shape
                ):
                    raise ValueError(
                        f"Invalid shape {raw_shape!r} for tensor {name!r} in {shard_name}"
                    )
                if (
                    not isinstance(raw_offsets, list)
                    or len(raw_offsets) != 2
                    or type(raw_offsets[0]) is not int
                    or type(raw_offsets[1]) is not int
                ):
                    raise ValueError(
                        f"Invalid data_offsets {raw_offsets!r} for tensor {name!r} in {shard_name}"
                    )
                shape = tuple(raw_shape)
                start, end = raw_offsets[0], raw_offsets[1]
                if start < 0 or end < start or data_start + end > len(mm):
                    raise ValueError(f"Out-of-bounds offsets for tensor {name!r} in {shard_name}")
                spans.append((start, end, name))
                self._entries[name] = (shard_idx, data_start, dtype_tag, shape, start, end)
                actual_shard_by_tensor[name] = shard_name
            spans.sort(key=lambda item: (item[0], item[1]))
            prev_end = 0
            for start, end, name in spans:
                if start < prev_end:
                    raise ValueError(
                        f"Overlapping safetensors byte range for {name!r} in {shard_name}"
                    )
                prev_end = end

        if expected_shard_by_tensor is not None:
            for tensor_name, expected_shard in expected_shard_by_tensor.items():
                actual_shard = actual_shard_by_tensor.get(tensor_name)
                if actual_shard != expected_shard:
                    raise ValueError(
                        f"Indexed tensor {tensor_name!r} missing from declared shard "
                        f"{expected_shard!r} (found in {actual_shard!r})"
                    )

    def close(self) -> None:
        for mm in self._mmaps:
            try:
                mm.close()
            except BufferError:
                pass
        for f in self._files:
            f.close()
        self._mmaps.clear()
        self._files.clear()

    def __enter__(self) -> SafetensorsCheckpoint:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def has(self, name: str) -> bool:
        return name in self._entries

    def dtype_of(self, name: str) -> str:
        if name not in self._entries:
            raise KeyError(f"Missing checkpoint tensor {name!r}")
        return self._entries[name][2]

    def shape_of(self, name: str) -> tuple[int, ...]:
        if name not in self._entries:
            raise KeyError(f"Missing checkpoint tensor {name!r}")
        return self._entries[name][3]

    def raw_array(
        self,
        name: str,
        expected_shape: tuple[int, ...],
        *,
        allowed_dtypes: tuple[str, ...] | None = None,
    ) -> np.ndarray:
        if name not in self._entries:
            raise KeyError(f"Missing checkpoint tensor {name!r}")
        shard_idx, data_start, dtype_tag, shape, start, end = self._entries[name]
        if shape != expected_shape:
            raise ValueError(f"Tensor {name!r} has shape {shape}, expected {expected_shape}")
        if allowed_dtypes is not None and dtype_tag not in allowed_dtypes:
            raise ValueError(
                f"Tensor {name!r} has dtype {dtype_tag}, expected one of {allowed_dtypes}"
            )
        if dtype_tag not in _DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype {dtype_tag!r} for {name!r}")
        np_dtype, itemsize = _DTYPE_MAP[dtype_tag]
        expected_nbytes = int(np.prod(expected_shape, dtype=np.int64)) * itemsize
        if end - start != expected_nbytes:
            raise ValueError(
                f"Tensor {name!r} byte length {end - start} != expected {expected_nbytes}"
            )
        self._used.add(name)
        mm = self._mmaps[shard_idx]
        view = np.frombuffer(
            mm, dtype=np_dtype, count=int(np.prod(expected_shape)), offset=data_start + start
        )
        return view.reshape(expected_shape)

    def bf16(self, name: str, expected_shape: tuple[int, ...]) -> np.ndarray:
        arr = self.raw_array(name, expected_shape, allowed_dtypes=("BF16", "F32"))
        if arr.dtype != BF16:
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values in checkpoint tensor {name!r}")
            out = np.ascontiguousarray(arr.astype(BF16))
        else:
            out = np.ascontiguousarray(arr)
        if np.any((out.view(np.uint16) & np.uint16(0x7F80)) == np.uint16(0x7F80)):
            raise ValueError(f"Non-finite BF16 values in checkpoint tensor {name!r}")
        return out

    def fp32(self, name: str, expected_shape: tuple[int, ...]) -> np.ndarray:
        arr = self.raw_array(name, expected_shape, allowed_dtypes=("F32", "BF16"))
        out = np.ascontiguousarray(arr.astype(np.float32))
        if not np.isfinite(out).all():
            raise ValueError(f"Non-finite FP32 values in checkpoint tensor {name!r}")
        return out

    def raw_bytes_u8(
        self,
        name: str,
        expected_shape: tuple[int, ...],
        *,
        allowed_dtypes: tuple[str, ...],
    ) -> np.ndarray:
        arr = self.raw_array(name, expected_shape, allowed_dtypes=allowed_dtypes)
        return np.ascontiguousarray(arr.view(np.uint8)).reshape(expected_shape)

    def unused(self) -> list[str]:
        return sorted(name for name in self._entries if name not in self._used)
