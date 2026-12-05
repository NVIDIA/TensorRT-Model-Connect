# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Safetensors checkpoint reader checked against an inventory derived from LasrConfig.

Every tensor's name, dtype and shape is verified from file headers before any data is read.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import ml_dtypes
import numpy as np

from .config import LasrConfig, read_json

_INDEX = "model.safetensors.index.json"
_SINGLE = "model.safetensors"
_FLOAT_DTYPES = frozenset({"F32", "F16", "BF16"})
_COUNTER = "num_batches_tracked"


def _open(path: Path):
    from safetensors import safe_open

    return safe_open(str(path), framework="numpy")


def _read_bf16_tensor(path: Path, name: str, expected_shape: tuple[int, ...]) -> np.ndarray:
    """Read one BF16 tensor directly via ml_dtypes without requiring torch or safetensors' numpy.bfloat16 lookup."""
    with path.open("rb") as fh:
        header_len_bytes = fh.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"lasr safetensors shard is truncated: {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"lasr safetensors header is truncated: {path}")
        header = json.loads(header_bytes.decode("utf-8"))
        entry = header[name]
        start, end = entry["data_offsets"]
        expected_bytes = int(np.prod(expected_shape, dtype=np.int64)) * 2
        if end - start != expected_bytes:
            raise ValueError(
                f"lasr BF16 tensor {name} byte size {end - start} does not match shape {expected_shape}")
        fh.seek(8 + header_len + start)
        raw = fh.read(expected_bytes)
        if len(raw) != expected_bytes:
            raise ValueError(f"lasr BF16 tensor {name} payload is truncated in {path}")
    return np.frombuffer(raw, dtype=ml_dtypes.bfloat16).reshape(expected_shape).astype(np.float32)


def inventory(cfg: LasrConfig) -> dict[str, tuple[int, ...]]:
    """Every tensor stored by ``LasrForCTC`` with its exact expected shape."""
    e = cfg.encoder
    hidden = e.hidden_size
    sub_c = e.subsampling_conv_channels
    sub_k = e.subsampling_conv_kernel_size
    out: dict[str, tuple[int, ...]] = {}

    def linear(name: str, rows: int, cols: int, bias: bool = True) -> None:
        out[name + ".weight"] = (rows, cols)
        if bias:
            out[name + ".bias"] = (rows,)

    def conv1d(name: str, out_c: int, in_c: int, k: int, bias: bool = True) -> None:
        out[name + ".weight"] = (out_c, in_c, k)
        if bias:
            out[name + ".bias"] = (out_c,)

    # Subsampler
    linear("encoder.subsampler.dense_0", hidden, e.num_mel_bins, bias=True)
    conv1d("encoder.subsampler.conv_0", hidden, hidden, sub_k, bias=True)
    conv1d("encoder.subsampler.conv_1", sub_c, hidden, sub_k, bias=True)
    linear("encoder.subsampler.dense_1", hidden, sub_c, bias=True)

    # Conformer encoder blocks
    for index in range(e.num_layers):
        base = f"encoder.layers.{index}."
        for ff in ("feed_forward1", "feed_forward2"):
            linear(base + ff + ".linear1", e.intermediate_size, hidden, bias=e.attention_bias)
            linear(base + ff + ".linear2", hidden, e.intermediate_size, bias=e.attention_bias)
        for norm_name in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"):
            out[base + norm_name + ".weight"] = (hidden,)
        linear(base + "self_attn.q_proj", e.attention_width, hidden, bias=e.attention_bias)
        linear(base + "self_attn.k_proj", e.kv_width, hidden, bias=e.attention_bias)
        linear(base + "self_attn.v_proj", e.kv_width, hidden, bias=e.attention_bias)
        linear(base + "self_attn.o_proj", hidden, e.attention_width, bias=e.attention_bias)
        conv1d(base + "conv.pointwise_conv1", 2 * hidden, hidden, 1, bias=e.convolution_bias)
        conv1d(base + "conv.depthwise_conv", hidden, 1, e.conv_kernel_size, bias=e.convolution_bias)
        out[base + "conv.norm.weight"] = (hidden,)
        out[base + "conv.norm.bias"] = (hidden,)
        out[base + "conv.norm.running_mean"] = (hidden,)
        out[base + "conv.norm.running_var"] = (hidden,)
        out[base + "conv.norm." + _COUNTER] = ()
        conv1d(base + "conv.pointwise_conv2", hidden, hidden, 1, bias=e.convolution_bias)

    # Final encoder norm and CTC head
    out["encoder.out_norm.weight"] = (hidden,)
    conv1d("ctc_head", cfg.vocab_size, hidden, 1, bias=True)
    return out


def _weight_map(model_dir: Path) -> dict[str, str]:
    index_path = model_dir / _INDEX
    if index_path.is_file():
        mapping = read_json(index_path).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"lasr checkpoint index has no weight_map: {index_path}")
        if not all(isinstance(shard, str) and shard and Path(shard).name == shard for shard in mapping.values()):
            raise ValueError("lasr checkpoint index names a shard outside the checkpoint directory")
        return dict(mapping)
    if not (model_dir / _SINGLE).is_file():
        raise FileNotFoundError(f"lasr needs {_INDEX} or {_SINGLE} in {model_dir}")
    with _open(model_dir / _SINGLE) as handle:
        return {name: _SINGLE for name in handle.keys()}


class Checkpoint:
    """Opened safetensors shards validated against the configuration inventory."""

    def __init__(self, model_dir: Path, cfg: LasrConfig):
        self._dir = Path(model_dir)
        self._expected = inventory(cfg)
        self._map = _weight_map(self._dir)
        missing = sorted(set(self._expected) - set(self._map))
        unexpected = sorted(set(self._map) - set(self._expected))
        if missing or unexpected:
            raise NotImplementedError(
                "lasr checkpoint does not match the module tree the configuration describes: "
                f"missing {missing[:8]}{'...' if len(missing) > 8 else ''}, "
                f"unexpected {unexpected[:8]}{'...' if len(unexpected) > 8 else ''}")
        self._handles: dict[str, object] = {}
        try:
            self._check_headers()
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Checkpoint:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        for handle in self._handles.values():
            handle.__exit__(None, None, None)
        self._handles.clear()

    def _handle(self, name: str):
        shard = self._map[name]
        handle = self._handles.get(shard)
        if handle is None:
            path = self._dir / shard
            if not path.is_file():
                raise FileNotFoundError(f"lasr checkpoint shard is missing: {path}")
            handle = _open(path).__enter__()
            self._handles[shard] = handle
        return handle

    def _check_headers(self) -> None:
        by_shard: dict[str, set[str]] = {}
        for name, shard in self._map.items():
            by_shard.setdefault(shard, set()).add(name)
        for shard, names in sorted(by_shard.items()):
            stored = set(self._handle(next(iter(names))).keys())
            if stored != names:
                raise NotImplementedError(
                    f"lasr checkpoint shard {shard} does not hold exactly the tensors mapped to it: "
                    f"unlisted {sorted(stored - names)[:8]}, missing {sorted(names - stored)[:8]}")
        for name, shape in self._expected.items():
            header = self._handle(name).get_slice(name)
            dtype, stored = str(header.get_dtype()), tuple(int(v) for v in header.get_shape())
            allowed = {"I64"} if name.endswith(_COUNTER) else _FLOAT_DTYPES
            if dtype not in allowed:
                raise NotImplementedError(f"lasr tensor {name} is {dtype}, not {'/'.join(sorted(allowed))}")
            if stored != shape:
                raise NotImplementedError(f"lasr tensor {name} has shape {stored}, not {shape}")

    def tensor(self, name: str) -> np.ndarray:
        """Read one floating tensor as float32 (supporting F32/F16/BF16 without torch); reject non-finite values."""
        if name.endswith(_COUNTER):
            raise KeyError(f"lasr never reads {name}")
        handle = self._handle(name)
        dtype = str(handle.get_slice(name).get_dtype())
        if dtype == "BF16":
            value = _read_bf16_tensor(self._dir / self._map[name], name, self._expected[name])
        else:
            value = np.asarray(handle.get_tensor(name), dtype=np.float32)
        if not np.all(np.isfinite(value)):
            raise ValueError(f"lasr tensor {name} holds non-finite values")
        return value
