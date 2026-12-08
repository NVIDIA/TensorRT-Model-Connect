# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Descriptor-confined safetensors loading with strict header and byte-range validation."""

from __future__ import annotations

import os
import struct
from pathlib import Path, PurePosixPath

import numpy as np

from .config import open_confined_fd, parse_json_object_bytes, read_confined_bytes

_ALLOWED_DTYPES = frozenset({"BF16", "F32", "F16"})
_DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4}
_MAX_SAFETENSORS_HEADER_BYTES = 128 * 1024 * 1024


def _pread_exact(fd: int, length: int, offset: int, label: str) -> bytes:
    if length == 0:
        return b""
    chunks: list[bytes] = []
    remaining = length
    cur = offset
    while remaining > 0:
        piece = os.pread(fd, min(remaining, 1 << 26), cur)
        if not piece:
            raise ValueError(f"unexpected EOF reading {label}")
        chunks.append(piece)
        cur += len(piece)
        remaining -= len(piece)
    return b"".join(chunks) if len(chunks) > 1 else chunks[0]


def _validated_rel_shard(shard_name: object, index_label: str) -> PurePosixPath:
    if not isinstance(shard_name, str) or not shard_name:
        raise ValueError(f"invalid shard filename {shard_name!r} in {index_label}")
    if "\\" in shard_name or "\x00" in shard_name:
        raise ValueError(f"unsafe shard filename {shard_name!r} in {index_label}")
    rel = PurePosixPath(shard_name)
    if rel.is_absolute() or any(part in ("..", ".", "") for part in rel.parts):
        raise ValueError(f"shard filename {shard_name!r} escapes component directory")
    return rel


def _open_shard_fds(component_dir: Path, *, root_dir: Path | None = None) -> list[tuple[str, int]]:
    base = component_dir if root_dir is None else root_dir
    prefix = Path() if root_dir is None else component_dir.relative_to(root_dir)

    for single_name in ("model.safetensors", "diffusion_pytorch_model.safetensors"):
        try:
            fd = open_confined_fd(base, prefix / single_name)
            return [(str(component_dir / single_name), fd)]
        except FileNotFoundError:
            continue

    for idx_name in (
        "model.safetensors.index.json",
        "diffusion_pytorch_model.safetensors.index.json",
    ):
        try:
            idx_bytes = read_confined_bytes(base, prefix / idx_name)
        except FileNotFoundError:
            continue
        idx_label = str(component_dir / idx_name)
        raw = parse_json_object_bytes(idx_bytes, idx_label)
        weight_map = raw.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid weight_map in {idx_label}")
        rel_shards = sorted({_validated_rel_shard(s, idx_label) for s in weight_map.values()})
        opened: list[tuple[str, int]] = []
        try:
            for rel_s in rel_shards:
                fd = open_confined_fd(base, prefix.joinpath(*rel_s.parts))
                opened.append((str(component_dir.joinpath(*rel_s.parts)), fd))
            return opened
        except Exception:
            for _, fd in opened:
                os.close(fd)
            raise

    raise FileNotFoundError(f"no safetensors weights found in {component_dir}")


def _parse_fd_header(
    fd: int, label: str
) -> tuple[int, dict[str, tuple[str, tuple[int, ...], int, int]]]:
    file_size = os.fstat(fd).st_size
    if file_size < 8:
        raise ValueError(f"truncated safetensors file {label}")
    (header_len,) = struct.unpack("<Q", _pread_exact(fd, 8, 0, label))
    if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
        raise ValueError(f"invalid safetensors header length {header_len} in {label}")
    header_bytes = _pread_exact(fd, header_len, 8, label)
    header = parse_json_object_bytes(header_bytes, label)
    data_start = 8 + header_len
    data_bytes = file_size - data_start

    parsed: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
    spans: list[tuple[int, int, str]] = []
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict) or "dtype" not in meta or "shape" not in meta:
            raise ValueError(f"malformed header entry for tensor {name!r} in {label}")
        dtype = meta["dtype"]
        if not isinstance(dtype, str) or dtype not in _ALLOWED_DTYPES:
            raise ValueError(f"unsupported dtype {dtype!r} for tensor {name!r} in {label}")
        dims = meta["shape"]
        if not isinstance(dims, list) or any(
            isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in dims
        ):
            raise ValueError(f"invalid shape {dims!r} for tensor {name!r} in {label}")
        numel = 1
        for d in dims:
            numel *= d
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) for x in offsets)
        ):
            raise ValueError(f"tensor {name!r} has invalid data_offsets in {label}")
        start, end = offsets[0], offsets[1]
        expected_nbytes = numel * _DTYPE_BYTES[dtype]
        if start < 0 or end < start or end > data_bytes or (end - start) != expected_nbytes:
            raise ValueError(
                f"tensor {name!r} byte span [{start}, {end}) does not match {expected_nbytes} bytes in {label}"
            )
        parsed[name] = (dtype, tuple(dims), data_start + start, expected_nbytes)
        spans.append((start, end, name))

    spans.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for start, end, name in spans:
        if start != cursor:
            reason = "overlaps previous tensor" if start < cursor else "leaves unreferenced gap"
            raise ValueError(f"tensor {name!r} byte span [{start}, {end}) {reason} in {label}")
        cursor = end
    if cursor != data_bytes:
        raise ValueError(f"safetensors payload coverage {cursor} != {data_bytes} bytes in {label}")
    return data_start, parsed


def inspect_headers(
    component_dir: Path, *, root_dir: Path | None = None
) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Read tensor names, dtypes, shapes, and byte offsets from confined safetensors descriptors."""
    opened = _open_shard_fds(component_dir, root_dir=root_dir)
    try:
        info: dict[str, tuple[str, tuple[int, ...]]] = {}
        for label, fd in opened:
            _, entries = _parse_fd_header(fd, label)
            for name, (dtype, shape, _, _) in entries.items():
                if name in info:
                    raise ValueError(f"duplicate tensor {name!r} across shards in {component_dir}")
                info[name] = (dtype, shape)
        return info
    finally:
        for _, fd in opened:
            os.close(fd)


def validate_expected_tensors(
    component_dir: Path,
    expected: dict[str, tuple[int, ...]],
    *,
    root_dir: Path | None = None,
) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Verify every required tensor name, dtype, shape, and byte range before loading."""
    headers = inspect_headers(component_dir, root_dir=root_dir)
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
    load_names: set[str] | None = None,
    root_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    """Validate headers and read ``load_names`` from the same verified file descriptors."""
    import ml_dtypes

    wanted = set(expected.keys()) if load_names is None else set(load_names)
    if not wanted.issubset(expected.keys()):
        raise ValueError("load_names must be a subset of expected")

    dtype_map = {
        "F32": np.dtype("<f4"),
        "F16": np.dtype("<f2"),
        "BF16": np.dtype(ml_dtypes.bfloat16),
    }

    opened = _open_shard_fds(component_dir, root_dir=root_dir)
    try:
        seen_shapes: dict[str, tuple[int, ...]] = {}
        shard_entries: list[tuple[str, int, dict[str, tuple[str, tuple[int, ...], int, int]]]] = []
        for label, fd in opened:
            _, entries = _parse_fd_header(fd, label)
            for name, (_, shape, _, _) in entries.items():
                if name in seen_shapes:
                    raise ValueError(f"duplicate tensor {name!r} across shards in {component_dir}")
                seen_shapes[name] = shape
            shard_entries.append((label, fd, entries))

        for name, expected_shape in expected.items():
            if name not in seen_shapes:
                raise KeyError(f"{component_dir} is missing required tensor {name!r}")
            if seen_shapes[name] != expected_shape:
                raise ValueError(
                    f"tensor {name!r} in {component_dir} has shape {seen_shapes[name]}, expected {expected_shape}"
                )

        loaded: dict[str, np.ndarray] = {}
        for label, fd, entries in shard_entries:
            for name, (dtype_str, shape, abs_off, nbytes) in entries.items():
                if name not in wanted:
                    continue
                raw = _pread_exact(fd, nbytes, abs_off, f"{label}:{name}")
                arr = np.frombuffer(raw, dtype=dtype_map[dtype_str]).reshape(shape).copy()
                finite_ok = (
                    bool(np.all(np.isfinite(arr.astype(np.float32))))
                    if dtype_str == "BF16"
                    else bool(np.all(np.isfinite(arr)))
                )
                if not finite_ok:
                    raise ValueError(f"tensor {name!r} in {component_dir} contains NaN or Inf")
                loaded[name] = np.ascontiguousarray(arr)

        missing = wanted - set(loaded.keys())
        if missing:
            raise KeyError(f"failed to load tensors {sorted(missing)[:5]} from {component_dir}")
        return loaded
    finally:
        for _, fd in opened:
            os.close(fd)


def to_bf16_checked(values: np.ndarray) -> np.ndarray:
    """Convert ``values`` to contiguous ``ml_dtypes.bfloat16`` and reject NaN/Inf after rounding."""
    import ml_dtypes

    array = np.asarray(values)
    if array.dtype != ml_dtypes.bfloat16:
        array = array.astype(np.float32).astype(ml_dtypes.bfloat16)
    if not np.all(np.isfinite(array)):
        raise ValueError("cogview4 weight or constant contains NaN or overflowed BF16")
    return np.ascontiguousarray(array)


def take(weights: dict[str, np.ndarray], name: str, shape: tuple[int, ...]) -> np.ndarray:
    if name not in weights:
        raise KeyError(f"missing weight {name!r}")
    arr = weights.pop(name)
    if tuple(arr.shape) != shape:
        raise ValueError(f"weight {name!r} has shape {arr.shape}, expected {shape}")
    return arr
