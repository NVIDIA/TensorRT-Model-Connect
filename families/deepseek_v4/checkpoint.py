# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validated safetensors checkpoint loader for DeepSeek-V4 (raw MXFP4/FP8 & HF BF16)."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open

from .config import (
    COMPRESSED_SPARSE_ATTENTION,
    HASH_MOE,
    HEAVILY_COMPRESSED_ATTENTION,
    DeepseekV4Config,
)

BF16 = np.dtype(ml_dtypes.bfloat16)
FP8_E4M3 = np.dtype(ml_dtypes.float8_e4m3fn)
FLOAT_SAFETENSORS_DTYPES = frozenset({"BF16", "F16", "F32"})
_SAFETENSORS_BPE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
# Largest BF16 finite value is ~3.3895e38 < 2^128.
# For MXFP4 (max |E2M1| = 6.0 < 2^3): E8M0 scale 2^(u-127) stays finite in BF16 when u <= 251.
# For FP8 E4M3 (max 448.0 < 2^9): E8M0 scale stays finite in BF16 when u <= 245 (else verify exact).
_MXFP4_SAFE_E8M0_MAX = 251
_FP8_SAFE_E8M0_MAX = 245


def _loads_strict_object(text: str, label: str) -> dict:
    def _no_dups(pairs):
        out: dict = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r} in {label}")
            out[k] = v
        return out

    parsed = json.loads(text, object_pairs_hook=_no_dups)
    if not isinstance(parsed, dict):
        raise ValueError(f"Invalid JSON object in {label}")
    return parsed


@dataclass(frozen=True)
class BlockFP8Weight:
    """128x128 block-scaled FP8 weight kept packed as raw uint8 E4M3 + UE8M0 scales."""

    weight: np.ndarray  # [out, in] uint8 (raw float8_e4m3fn bytes)
    scale: np.ndarray  # [out // block_m, in // block_n] uint8 (raw float8_e8m0fnu bytes)
    block_size: tuple[int, int]


@dataclass(frozen=True)
class MXFP4ExpertStack:
    """Stacked MXFP4 routed-expert projection [E, out, in//2] + [E, out, in//32]."""

    packed: np.ndarray  # [E, out, in // 2] uint8 (two E2M1 nibbles per byte, low first)
    scale: np.ndarray  # [E, out, in // 32] uint8 (raw float8_e8m0fnu bytes)


def _read_safetensors_header(path: Path) -> dict[str, dict]:
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        raw_len = stream.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors file: {path.name}")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > 256 << 20 or 8 + header_len > file_size:
            raise ValueError(f"Invalid safetensors header length in {path.name}: {header_len}")
        header = _loads_strict_object(stream.read(header_len).decode("utf-8"), path.name)
    payload_size = file_size - (8 + header_len)
    tensors: dict[str, dict] = {}
    spans: list[tuple[int, int, str]] = []
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"Malformed header entry for {name} in {path.name}")
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if (
            dtype not in _SAFETENSORS_BPE
            or not isinstance(shape, list)
            or any(type(d) is not int or d < 0 for d in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(o) is not int for o in offsets)
        ):
            raise ValueError(f"Malformed metadata for {name} in {path.name}")
        start, end = offsets
        expected_bytes = _SAFETENSORS_BPE[dtype]
        for dim in shape:
            expected_bytes *= dim
        if start < 0 or end < start or end > payload_size or (end - start) != expected_bytes:
            raise ValueError(f"Invalid data_offsets for {name} in {path.name}: {offsets}")
        spans.append((start, end, name))
        tensors[name] = meta
    spans.sort()
    for prev, curr in zip(spans, spans[1:]):
        if prev[1] > curr[0]:
            raise ValueError(f"Overlapping data_offsets in {path.name}: {prev[2]} and {curr[2]}")
    return tensors


def _discover_shards(model_dir: Path) -> tuple[dict[str, Path], dict[str, dict]]:
    index_path = model_dir / "model.safetensors.index.json"
    single_path = model_dir / "model.safetensors"
    tensor_to_shard: dict[str, Path] = {}
    headers: dict[str, dict] = {}
    if index_path.is_file():
        index = _loads_strict_object(index_path.read_text(encoding="utf-8"), index_path.name)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("model.safetensors.index.json must contain a non-empty weight_map")
        by_shard: dict[Path, set[str]] = {}
        for name, rel in weight_map.items():
            if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
                raise ValueError(f"Invalid safetensors shard path for {name}: {rel}")
            shard = model_dir / rel
            if not shard.is_file():
                raise ValueError(f"Missing safetensors shard for {name}: {rel}")
            by_shard.setdefault(shard, set()).add(name)
        for shard, expected in by_shard.items():
            shard_hdr = _read_safetensors_header(shard)
            if set(shard_hdr.keys()) != expected:
                raise ValueError(f"Shard {shard.name} tensors do not match weight_map")
            for name, meta in shard_hdr.items():
                tensor_to_shard[name] = shard
                headers[name] = meta
        return tensor_to_shard, headers
    if single_path.is_file():
        shard_hdr = _read_safetensors_header(single_path)
        for name, meta in shard_hdr.items():
            tensor_to_shard[name] = single_path
            headers[name] = meta
        return tensor_to_shard, headers
    raise FileNotFoundError(f"No safetensors checkpoint found in {model_dir}")


def _check_header(
    headers: dict[str, dict], name: str, shape: tuple[int, ...], dtypes: frozenset[str]
) -> None:
    meta = headers.get(name)
    if meta is None:
        raise ValueError(f"Missing DeepSeek-V4 checkpoint tensor: {name}")
    actual_shape = tuple(meta["shape"])
    actual_dtype = meta["dtype"]
    if actual_shape != shape:
        raise ValueError(f"Tensor {name} shape {actual_shape} does not match expected {shape}")
    if actual_dtype not in dtypes:
        raise ValueError(f"Tensor {name} dtype {actual_dtype} is not in {sorted(dtypes)}")


def _expected_fp8_shapes(
    out_dim: int, in_dim: int, block: tuple[int, int]
) -> tuple[tuple[int, int], tuple[int, int]]:
    bm, bn = block
    return (out_dim, in_dim), ((out_dim + bm - 1) // bm, (in_dim + bn - 1) // bn)


class DeepseekV4Checkpoint:
    """Header-validated lazy checkpoint reader supporting raw DeepSeek-V4 and HF layouts."""

    def __init__(self, model_dir: Path, cfg: DeepseekV4Config) -> None:
        self.model_dir = Path(model_dir)
        self.cfg = cfg
        self._shards, self._headers = _discover_shards(self.model_dir)
        self.raw_layout = "embed.weight" in self._headers
        if not self.raw_layout and "model.embed_tokens.weight" not in self._headers:
            raise ValueError("Unrecognized DeepSeek-V4 checkpoint tensor naming")
        if self.cfg.quantized and not self.raw_layout:
            raise ValueError("Quantized DeepSeek-V4 requires the raw MXFP4/FP8 checkpoint layout")
        self._open_readers: dict[Path, object] = {}
        self._raw_files: dict[Path, tuple[object, int]] = {}
        self._validate_all_headers()

    def _reader(self, name: str):
        shard = self._shards[name]
        reader = self._open_readers.get(shard)
        if reader is None:
            reader = safe_open(str(shard), framework="numpy")
            self._open_readers[shard] = reader
        return reader

    def close(self) -> None:
        self._open_readers.clear()
        for stream, _ in self._raw_files.values():
            stream.close()
        self._raw_files.clear()

    def __enter__(self) -> DeepseekV4Checkpoint:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _raw_bytes(self, name: str) -> np.ndarray:
        """Read raw bytes directly from the safetensors file (safe for F8_E8M0 & F8_E4M3)."""
        shard = self._shards[name]
        meta = self._headers[name]
        start, end = meta["data_offsets"]
        entry = self._raw_files.get(shard)
        if entry is None:
            stream = shard.open("rb")
            (header_len,) = struct.unpack("<Q", stream.read(8))
            entry = (stream, 8 + header_len)
            self._raw_files[shard] = entry
        stream, data_base = entry
        stream.seek(data_base + start)
        buf = stream.read(end - start)
        if len(buf) != end - start:
            raise ValueError(f"Truncated tensor payload for {name}")
        return np.frombuffer(buf, dtype=np.uint8).reshape(tuple(meta["shape"])).copy()

    def _validate_linear_header(
        self, name: str, out_dim: int, in_dim: int, *, quantized: bool
    ) -> None:
        if quantized:
            assert self.cfg.fp8_block_size is not None
            w_shape, s_shape = _expected_fp8_shapes(out_dim, in_dim, self.cfg.fp8_block_size)
            _check_header(self._headers, f"{name}.weight", w_shape, frozenset({"F8_E4M3"}))
            _check_header(self._headers, f"{name}.scale", s_shape, frozenset({"F8_E8M0"}))
        else:
            _check_header(self._headers, f"{name}.weight", (out_dim, in_dim), FLOAT_SAFETENSORS_DTYPES)

    def _validate_all_headers(self) -> None:
        c = self.cfg
        h, d, q_rank = c.hidden_size, c.head_dim, c.q_lora_rank
        hc, mix_hc = c.hc_mult, (2 + c.hc_mult) * c.hc_mult
        o_inner = c.o_groups * c.o_lora_rank
        o_in = c.num_attention_heads * d // c.o_groups
        inter = c.moe_intermediate_size

        if self.raw_layout:
            _check_header(self._headers, "embed.weight", (c.vocab_size, h), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, "head.weight", (c.vocab_size, h), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, "norm.weight", (h,), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, "hc_head_fn", (hc, hc * h), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, "hc_head_base", (hc,), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, "hc_head_scale", (1,), FLOAT_SAFETENSORS_DTYPES)
        else:
            _check_header(
                self._headers, "model.embed_tokens.weight", (c.vocab_size, h), FLOAT_SAFETENSORS_DTYPES
            )
            _check_header(self._headers, "lm_head.weight", (c.vocab_size, h), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, "model.norm.weight", (h,), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, "model.hc_head.hc_fn", (hc, hc * h), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, "model.hc_head.hc_base", (hc,), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, "model.hc_head.hc_scale", (1,), FLOAT_SAFETENSORS_DTYPES)

        for layer in range(c.num_hidden_layers):
            self._validate_layer_headers(layer, h, d, q_rank, hc, mix_hc, o_inner, o_in, inter)

    def _validate_layer_headers(
        self,
        layer: int,
        h: int,
        d: int,
        q_rank: int,
        hc: int,
        mix_hc: int,
        o_inner: int,
        o_in: int,
        inter: int,
    ) -> None:
        c = self.cfg
        if self.raw_layout:
            p = f"layers.{layer}"
            _check_header(self._headers, f"{p}.attn_norm.weight", (h,), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, f"{p}.ffn_norm.weight", (h,), FLOAT_SAFETENSORS_DTYPES)
            for tag in ("attn", "ffn"):
                _check_header(self._headers, f"{p}.hc_{tag}_fn", (mix_hc, hc * h), FLOAT_SAFETENSORS_DTYPES)
                _check_header(self._headers, f"{p}.hc_{tag}_base", (mix_hc,), FLOAT_SAFETENSORS_DTYPES)
                _check_header(self._headers, f"{p}.hc_{tag}_scale", (3,), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, f"{p}.attn.attn_sink", (c.num_attention_heads,), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, f"{p}.attn.q_norm.weight", (q_rank,), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, f"{p}.attn.kv_norm.weight", (d,), FLOAT_SAFETENSORS_DTYPES)
            self._validate_linear_header(f"{p}.attn.wq_a", q_rank, h, quantized=c.quantized)
            self._validate_linear_header(
                f"{p}.attn.wq_b", c.num_attention_heads * d, q_rank, quantized=c.quantized
            )
            self._validate_linear_header(f"{p}.attn.wkv", d, h, quantized=c.quantized)
            self._validate_linear_header(f"{p}.attn.wo_a", o_inner, o_in, quantized=c.quantized)
            self._validate_linear_header(f"{p}.attn.wo_b", h, o_inner, quantized=c.quantized)
            self._validate_compressor_headers_raw(layer, p, h, d, q_rank)
            self._validate_moe_headers_raw(layer, p, h, inter)
            return

        p = f"model.layers.{layer}"
        _check_header(self._headers, f"{p}.input_layernorm.weight", (h,), FLOAT_SAFETENSORS_DTYPES)
        _check_header(
            self._headers, f"{p}.post_attention_layernorm.weight", (h,), FLOAT_SAFETENSORS_DTYPES
        )
        for tag in ("attn_hc", "ffn_hc"):
            _check_header(self._headers, f"{p}.{tag}.fn", (mix_hc, hc * h), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, f"{p}.{tag}.base", (mix_hc,), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, f"{p}.{tag}.scale", (3,), FLOAT_SAFETENSORS_DTYPES)
        _check_header(self._headers, f"{p}.self_attn.sinks", (c.num_attention_heads,), FLOAT_SAFETENSORS_DTYPES)
        _check_header(self._headers, f"{p}.self_attn.q_a_norm.weight", (q_rank,), FLOAT_SAFETENSORS_DTYPES)
        _check_header(self._headers, f"{p}.self_attn.kv_norm.weight", (d,), FLOAT_SAFETENSORS_DTYPES)
        for name, out_d, in_d in (
            ("q_a_proj", q_rank, h),
            ("q_b_proj", c.num_attention_heads * d, q_rank),
            ("kv_proj", d, h),
            ("o_a_proj", o_inner, o_in),
            ("o_b_proj", h, o_inner),
        ):
            self._validate_linear_header(f"{p}.self_attn.{name}", out_d, in_d, quantized=False)
        self._validate_compressor_headers_hf(layer, p, h, d, q_rank)
        self._validate_moe_headers_hf(layer, p, h, inter)

    def _validate_compressor_headers_raw(
        self, layer: int, p: str, h: int, d: int, q_rank: int
    ) -> None:
        c = self.cfg
        kind = c.layer_types[layer]
        if kind == HEAVILY_COMPRESSED_ATTENTION:
            r = c.hca_compress_rate
            _check_header(self._headers, f"{p}.attn.compressor.ape", (r, d), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, f"{p}.attn.compressor.norm.weight", (d,), FLOAT_SAFETENSORS_DTYPES)
            self._validate_linear_header(f"{p}.attn.compressor.wkv", d, h, quantized=False)
            self._validate_linear_header(f"{p}.attn.compressor.wgate", d, h, quantized=False)
        elif kind == COMPRESSED_SPARSE_ATTENTION:
            r = c.csa_compress_rate
            _check_header(self._headers, f"{p}.attn.compressor.ape", (r, 2 * d), FLOAT_SAFETENSORS_DTYPES)
            _check_header(self._headers, f"{p}.attn.compressor.norm.weight", (d,), FLOAT_SAFETENSORS_DTYPES)
            self._validate_linear_header(f"{p}.attn.compressor.wkv", 2 * d, h, quantized=False)
            self._validate_linear_header(f"{p}.attn.compressor.wgate", 2 * d, h, quantized=False)
            idim = c.index_head_dim
            _check_header(
                self._headers, f"{p}.attn.indexer.compressor.ape", (r, 2 * idim), FLOAT_SAFETENSORS_DTYPES
            )
            _check_header(
                self._headers, f"{p}.attn.indexer.compressor.norm.weight", (idim,), FLOAT_SAFETENSORS_DTYPES
            )
            self._validate_linear_header(f"{p}.attn.indexer.compressor.wkv", 2 * idim, h, quantized=False)
            self._validate_linear_header(f"{p}.attn.indexer.compressor.wgate", 2 * idim, h, quantized=False)
            self._validate_linear_header(
                f"{p}.attn.indexer.weights_proj", c.index_n_heads, h, quantized=False
            )
            self._validate_linear_header(
                f"{p}.attn.indexer.wq_b", c.index_n_heads * idim, q_rank, quantized=c.quantized
            )

    def _validate_compressor_headers_hf(
        self, layer: int, p: str, h: int, d: int, q_rank: int
    ) -> None:
        c = self.cfg
        kind = c.layer_types[layer]
        if kind == HEAVILY_COMPRESSED_ATTENTION:
            r = c.hca_compress_rate
            _check_header(
                self._headers, f"{p}.self_attn.compressor.position_bias", (r, d), FLOAT_SAFETENSORS_DTYPES
            )
            _check_header(
                self._headers, f"{p}.self_attn.compressor.kv_norm.weight", (d,), FLOAT_SAFETENSORS_DTYPES
            )
            self._validate_linear_header(f"{p}.self_attn.compressor.kv_proj", d, h, quantized=False)
            self._validate_linear_header(f"{p}.self_attn.compressor.gate_proj", d, h, quantized=False)
        elif kind == COMPRESSED_SPARSE_ATTENTION:
            r = c.csa_compress_rate
            _check_header(
                self._headers,
                f"{p}.self_attn.compressor.position_bias",
                (r, 2 * d),
                FLOAT_SAFETENSORS_DTYPES,
            )
            _check_header(
                self._headers, f"{p}.self_attn.compressor.kv_norm.weight", (d,), FLOAT_SAFETENSORS_DTYPES
            )
            self._validate_linear_header(f"{p}.self_attn.compressor.kv_proj", 2 * d, h, quantized=False)
            self._validate_linear_header(f"{p}.self_attn.compressor.gate_proj", 2 * d, h, quantized=False)
            idim = c.index_head_dim
            ip = f"{p}.self_attn.compressor.indexer"
            _check_header(
                self._headers, f"{ip}.position_bias", (r, 2 * idim), FLOAT_SAFETENSORS_DTYPES
            )
            _check_header(self._headers, f"{ip}.kv_norm.weight", (idim,), FLOAT_SAFETENSORS_DTYPES)
            self._validate_linear_header(f"{ip}.kv_proj", 2 * idim, h, quantized=False)
            self._validate_linear_header(f"{ip}.gate_proj", 2 * idim, h, quantized=False)
            self._validate_linear_header(
                f"{ip}.scorer.weights_proj", c.index_n_heads, h, quantized=False
            )
            self._validate_linear_header(
                f"{ip}.q_b_proj", c.index_n_heads * idim, q_rank, quantized=False
            )

    def _validate_moe_headers_raw(self, layer: int, p: str, h: int, inter: int) -> None:
        c = self.cfg
        _check_header(
            self._headers, f"{p}.ffn.gate.weight", (c.n_routed_experts, h), FLOAT_SAFETENSORS_DTYPES
        )
        if c.mlp_layer_types[layer] == HASH_MOE:
            _check_header(
                self._headers,
                f"{p}.ffn.gate.tid2eid",
                (c.vocab_size, c.num_experts_per_tok),
                frozenset({"I64", "I32"}),
            )
        else:
            _check_header(
                self._headers, f"{p}.ffn.gate.bias", (c.n_routed_experts,), FLOAT_SAFETENSORS_DTYPES
            )
        self._validate_linear_header(f"{p}.ffn.shared_experts.w1", inter, h, quantized=c.quantized)
        self._validate_linear_header(f"{p}.ffn.shared_experts.w2", h, inter, quantized=c.quantized)
        self._validate_linear_header(f"{p}.ffn.shared_experts.w3", inter, h, quantized=c.quantized)
        for e in range(c.n_routed_experts):
            ep = f"{p}.ffn.experts.{e}"
            if c.quantized:
                _check_header(self._headers, f"{ep}.w1.weight", (inter, h // 2), frozenset({"I8", "U8"}))
                _check_header(self._headers, f"{ep}.w1.scale", (inter, h // 32), frozenset({"F8_E8M0"}))
                _check_header(self._headers, f"{ep}.w2.weight", (h, inter // 2), frozenset({"I8", "U8"}))
                _check_header(self._headers, f"{ep}.w2.scale", (h, inter // 32), frozenset({"F8_E8M0"}))
                _check_header(self._headers, f"{ep}.w3.weight", (inter, h // 2), frozenset({"I8", "U8"}))
                _check_header(self._headers, f"{ep}.w3.scale", (inter, h // 32), frozenset({"F8_E8M0"}))
            else:
                self._validate_linear_header(f"{ep}.w1", inter, h, quantized=False)
                self._validate_linear_header(f"{ep}.w2", h, inter, quantized=False)
                self._validate_linear_header(f"{ep}.w3", inter, h, quantized=False)

    def _validate_moe_headers_hf(self, layer: int, p: str, h: int, inter: int) -> None:
        c = self.cfg
        _check_header(
            self._headers, f"{p}.mlp.gate.weight", (c.n_routed_experts, h), FLOAT_SAFETENSORS_DTYPES
        )
        if c.mlp_layer_types[layer] == HASH_MOE:
            _check_header(
                self._headers,
                f"{p}.mlp.gate.tid2eid",
                (c.vocab_size, c.num_experts_per_tok),
                frozenset({"I64", "I32"}),
            )
        else:
            _check_header(
                self._headers,
                f"{p}.mlp.gate.e_score_correction_bias",
                (c.n_routed_experts,),
                FLOAT_SAFETENSORS_DTYPES,
            )
        self._validate_linear_header(f"{p}.mlp.shared_experts.gate_proj", inter, h, quantized=False)
        self._validate_linear_header(f"{p}.mlp.shared_experts.up_proj", inter, h, quantized=False)
        self._validate_linear_header(f"{p}.mlp.shared_experts.down_proj", h, inter, quantized=False)
        _check_header(
            self._headers,
            f"{p}.mlp.experts.gate_up_proj",
            (c.n_routed_experts, 2 * inter, h),
            FLOAT_SAFETENSORS_DTYPES,
        )
        _check_header(
            self._headers,
            f"{p}.mlp.experts.down_proj",
            (c.n_routed_experts, h, inter),
            FLOAT_SAFETENSORS_DTYPES,
        )

    def get_f32(self, raw_name: str, hf_name: str) -> np.ndarray:
        key = raw_name if self.raw_layout else hf_name
        arr = np.asarray(self._reader(key).get_tensor(key), dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in checkpoint tensor {key}")
        return np.ascontiguousarray(arr)

    def get_bf16(self, raw_name: str, hf_name: str) -> np.ndarray:
        key = raw_name if self.raw_layout else hf_name
        arr = np.asarray(self._reader(key).get_tensor(key), dtype=BF16)
        if not np.isfinite(arr.astype(np.float32)).all():
            raise ValueError(f"Non-finite values in checkpoint tensor {key}")
        return np.ascontiguousarray(arr)

    def get_linear(self, raw_stem: str, hf_stem: str) -> np.ndarray | BlockFP8Weight:
        if self.cfg.quantized:
            assert self.cfg.fp8_block_size is not None
            w = self._raw_bytes(f"{raw_stem}.weight")
            s = self._raw_bytes(f"{raw_stem}.scale")
            if (s == 0xFF).any():
                raise ValueError(f"Invalid E8M0 NaN scale (0xFF) in {raw_stem}.scale")
            if ((w & 0x7F) == 0x7F).any():
                raise ValueError(f"Invalid FP8 E4M3 NaN weight in {raw_stem}.weight")
            if s.size and int(s.max()) > _FP8_SAFE_E8M0_MAX:
                bm, bn = self.cfg.fp8_block_size
                out_d, in_d = w.shape
                bf16_max = float(ml_dtypes.finfo(BF16).max)
                w_abs = np.abs(w.view(FP8_E4M3).astype(np.float64))
                s_f64 = np.exp2(s.astype(np.float64) - 127.0)
                s_full = np.repeat(np.repeat(s_f64, bm, axis=0), bn, axis=1)[:out_d, :in_d]
                if bool((w_abs * s_full > bf16_max).any()):
                    raise ValueError(f"Block-FP8 dequantization overflows BF16 in {raw_stem}")
            return BlockFP8Weight(weight=w, scale=s, block_size=self.cfg.fp8_block_size)
        return self.get_bf16(f"{raw_stem}.weight", f"{hf_stem}.weight")

    def get_tid2eid(self, layer: int) -> np.ndarray:
        key = (
            f"layers.{layer}.ffn.gate.tid2eid"
            if self.raw_layout
            else f"model.layers.{layer}.mlp.gate.tid2eid"
        )
        arr = np.asarray(self._reader(key).get_tensor(key))
        if arr.min() < 0 or arr.max() >= self.cfg.n_routed_experts:
            raise ValueError(f"Out-of-range expert index in {key}")
        return np.ascontiguousarray(arr.astype(np.int32))

    def get_routed_experts(
        self, layer: int
    ) -> tuple[MXFP4ExpertStack | np.ndarray, MXFP4ExpertStack | np.ndarray, MXFP4ExpertStack | np.ndarray]:
        """Return (w1_gate, w3_up, w2_down) for all routed experts of ``layer``."""
        c = self.cfg
        if self.cfg.quantized:
            specs = (
                ("w1", c.moe_intermediate_size, c.hidden_size),
                ("w3", c.moe_intermediate_size, c.hidden_size),
                ("w2", c.hidden_size, c.moe_intermediate_size),
            )
            packed_by_proj = {
                proj: np.empty((c.n_routed_experts, out_d, in_d // 2), dtype=np.uint8)
                for proj, out_d, in_d in specs
            }
            scale_by_proj = {
                proj: np.empty((c.n_routed_experts, out_d, in_d // 32), dtype=np.uint8)
                for proj, out_d, in_d in specs
            }
            # Read expert tensors in (shard, file_offset) order for sequential I/O throughput.
            reads: list[tuple[str, int, str, int, bool, str]] = []
            for proj, _, _ in specs:
                for e in range(c.n_routed_experts):
                    ep = f"layers.{layer}.ffn.experts.{e}.{proj}"
                    for is_scale, suffix in ((False, "weight"), (True, "scale")):
                        name = f"{ep}.{suffix}"
                        reads.append(
                            (str(self._shards[name]), self._headers[name]["data_offsets"][0], proj, e, is_scale, name)
                        )
            reads.sort(key=lambda item: (item[0], item[1]))
            for _, _, proj, e, is_scale, name in reads:
                data = self._raw_bytes(name)
                if is_scale:
                    if (data == 0xFF).any():
                        raise ValueError(f"Invalid E8M0 NaN scale (0xFF) in {name}")
                    scale_by_proj[proj][e] = data
                else:
                    packed_by_proj[proj][e] = data
            for proj in ("w1", "w3", "w2"):
                s_arr = scale_by_proj[proj]
                if s_arr.size and int(s_arr.max()) > _MXFP4_SAFE_E8M0_MAX:
                    p_arr = packed_by_proj[proj]
                    bf16_max = float(ml_dtypes.finfo(BF16).max)
                    # Per-byte max |E2M1| across both nibbles (256-entry LUT -> O(1) memory).
                    e2m1_abs = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
                    b_idx = np.arange(256, dtype=np.int32)
                    byte_max = np.maximum(e2m1_abs[b_idx & 0x7], e2m1_abs[(b_idx >> 4) & 0x7])
                    for e_idx in range(c.n_routed_experts):
                        se = s_arr[e_idx]
                        if int(se.max()) <= _MXFP4_SAFE_E8M0_MAX:
                            continue
                        pe = p_arr[e_idx].reshape(se.shape[0], se.shape[1], 16)
                        grp_max = byte_max[pe].max(axis=-1)
                        sc = np.exp2(se.astype(np.float64) - 127.0)
                        if bool((grp_max * sc > bf16_max).any()):
                            raise ValueError(
                                f"MXFP4 dequantization overflows BF16 in layer {layer} expert {e_idx} {proj}"
                            )
            return (
                MXFP4ExpertStack(packed=packed_by_proj["w1"], scale=scale_by_proj["w1"]),
                MXFP4ExpertStack(packed=packed_by_proj["w3"], scale=scale_by_proj["w3"]),
                MXFP4ExpertStack(packed=packed_by_proj["w2"], scale=scale_by_proj["w2"]),
            )

        if self.raw_layout:
            w1 = np.stack(
                [self.get_bf16(f"layers.{layer}.ffn.experts.{e}.w1.weight", "") for e in range(c.n_routed_experts)]
            )
            w3 = np.stack(
                [self.get_bf16(f"layers.{layer}.ffn.experts.{e}.w3.weight", "") for e in range(c.n_routed_experts)]
            )
            w2 = np.stack(
                [self.get_bf16(f"layers.{layer}.ffn.experts.{e}.w2.weight", "") for e in range(c.n_routed_experts)]
            )
            return np.ascontiguousarray(w1), np.ascontiguousarray(w3), np.ascontiguousarray(w2)

        gate_up = self.get_bf16("", f"model.layers.{layer}.mlp.experts.gate_up_proj")
        inter = c.moe_intermediate_size
        w1 = np.ascontiguousarray(gate_up[:, :inter, :])
        w3 = np.ascontiguousarray(gate_up[:, inter:, :])
        w2 = self.get_bf16("", f"model.layers.{layer}.mlp.experts.down_proj")
        return w1, w3, w2
