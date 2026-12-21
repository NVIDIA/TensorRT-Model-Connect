# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reader and dequantizer for Mirage ``.cact`` weight archives."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import struct
from pathlib import Path

import numpy as np

from .config import ENGRAM_SUB_DIM, ENGRAM_TAPS, MirageConfig

_HEADER_INTS = 48
_HEADER_BYTES = 196
_RECORD_BYTES = 44
_DTYPE_FP16 = 1
_DTYPE_FP32 = 2
_DTYPE_CODEBOOK = 3
_DTYPE_BYTES = 4
_META_SPACE = "\u2581"
_MAX_CODEBOOK_GROUP = 4096
_MAX_TENSOR_ELEMENTS = 1 << 28
_MAX_TOKENIZER_PIECES = 1 << 20
_MAX_TOKENIZER_BYTES = 64 * 1024 * 1024
_MAX_VOCAB_SIZE = 1 << 20


@dataclass(frozen=True)
class CactRecord:
    dtype: int
    shape: tuple[int, ...]
    offset: int
    nbytes: int
    group: int
    bits: int


@dataclass(frozen=True)
class MirageTokenizer:
    pieces: tuple[str, ...]
    scores: tuple[float, ...]
    types: tuple[int, ...]
    pad_id: int
    eos_id: int
    bos_id: int
    unk_id: int
    add_dummy_prefix: bool
    byte_fallback: bool

    @property
    def size(self) -> int:
        return len(self.pieces)

    def piece_id(self, piece: str) -> int:
        for index, candidate in enumerate(self.pieces):
            if candidate == piece:
                return index
        raise KeyError(f"mirage tokenizer does not contain piece {piece!r}")

    def encode(self, text: str) -> list[int]:
        """Encode plain text or special markers using the archive's BPE table."""
        piece_to_id = {piece: idx for idx, piece in enumerate(self.pieces)}
        byte_to_id = {
            int(piece[3:5], 16): idx
            for idx, piece in enumerate(self.pieces)
            if self.types[idx] == 4 and len(piece) == 6 and piece.startswith("<0x")
        }
        markers = sorted(
            (piece for idx, piece in enumerate(self.pieces) if self.types[idx] == 3),
            key=len,
            reverse=True,
        )
        escaped = text.replace(" ", _META_SPACE)
        if self.add_dummy_prefix and not any(escaped.startswith(m) for m in markers):
            escaped = _META_SPACE + escaped

        def encode_segment(segment: str) -> list[int]:
            symbols = list(segment)
            while len(symbols) > 1:
                best_score = -1e30
                best_pos = -1
                for pos in range(len(symbols) - 1):
                    idx = piece_to_id.get(symbols[pos] + symbols[pos + 1])
                    if idx is not None and self.scores[idx] > best_score:
                        best_score = self.scores[idx]
                        best_pos = pos
                if best_pos < 0:
                    break
                symbols[best_pos : best_pos + 2] = [symbols[best_pos] + symbols[best_pos + 1]]
            out: list[int] = []
            for sym in symbols:
                idx = piece_to_id.get(sym)
                if idx is not None:
                    out.append(idx)
                elif self.byte_fallback:
                    for b in sym.encode("utf-8"):
                        out.append(byte_to_id[b])
                else:
                    out.append(self.unk_id)
            return out

        ids: list[int] = []
        buf = ""
        pos = 0
        while pos < len(escaped):
            match = next((m for m in markers if escaped.startswith(m, pos)), None)
            if match is not None:
                if buf:
                    ids.extend(encode_segment(buf))
                    buf = ""
                ids.append(piece_to_id[match])
                pos += len(match)
            else:
                buf += escaped[pos]
                pos += 1
        if buf:
            ids.extend(encode_segment(buf))
        return ids

    def decode(self, ids: list[int] | tuple[int, ...]) -> str:
        raw = bytearray()
        for idx in ids:
            if 0 <= idx < self.size:
                kind = self.types[idx]
                if kind == 4:
                    raw.append(int(self.pieces[idx][3:5], 16))
                elif kind in (1, 2):
                    continue
                else:
                    raw.extend(self.pieces[idx].encode("utf-8"))
        text = raw.decode("utf-8", errors="replace").replace(_META_SPACE, " ")
        if self.add_dummy_prefix and text.startswith(" "):
            text = text[1:]
        return text

    def to_json(self) -> dict:
        return {
            "pieces": list(self.pieces),
            "types": list(self.types),
            "pad_id": self.pad_id,
            "eos_id": self.eos_id,
            "bos_id": self.bos_id,
            "unk_id": self.unk_id,
            "add_dummy_prefix": self.add_dummy_prefix,
            "byte_fallback": self.byte_fallback,
        }


_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _parse_byte_piece(piece: str) -> int | None:
    if len(piece) != 6 or not (piece.startswith("<0x") and piece.endswith(">")):
        return None
    if piece[3] not in _HEX_DIGITS or piece[4] not in _HEX_DIGITS:
        return None
    return int(piece[3:5], 16)


def parse_tokenizer_blob(blob: bytes) -> MirageTokenizer:
    if len(blob) < 24:
        raise ValueError("mirage tokenizer blob is truncated")
    n_tok, pad_id, eos_id, bos_id, unk_id = struct.unpack_from("<5I", blob, 0)
    if n_tok == 0 or n_tok > _MAX_TOKENIZER_PIECES:
        raise ValueError(
            f"mirage tokenizer blob piece count {n_tok} must be in [1, {_MAX_TOKENIZER_PIECES}]"
        )
    for label, idx in (("pad_id", pad_id), ("eos_id", eos_id), ("bos_id", bos_id), ("unk_id", unk_id)):
        if idx >= n_tok:
            raise ValueError(f"mirage tokenizer {label}={idx} is out of range for {n_tok} pieces")
    add_dummy = blob[20] == 1
    byte_fallback = blob[21] == 1
    pieces: list[str] = []
    scores: list[float] = []
    types: list[int] = []
    seen_pieces: set[str] = set()
    seen_bytes: set[int] = set()
    offset = 24
    for idx in range(n_tok):
        if offset + 7 > len(blob):
            raise ValueError("mirage tokenizer blob ended inside piece header")
        score, kind, length = struct.unpack_from("<fBH", blob, offset)
        if not math.isfinite(score):
            raise ValueError(f"mirage tokenizer piece {idx} has non-finite score {score!r}")
        offset += 7
        if offset + length > len(blob):
            raise ValueError("mirage tokenizer blob ended inside piece text")
        text = blob[offset : offset + length].decode("utf-8")
        if not text:
            raise ValueError(f"mirage tokenizer piece {idx} (type={kind}) must not be empty")
        if text in seen_pieces:
            raise ValueError(f"mirage tokenizer contains duplicate piece {text!r}")
        seen_pieces.add(text)
        if kind > 16:
            raise ValueError(f"mirage tokenizer piece {idx} has unsupported type={kind}")
        if kind == 4:
            byte_val = _parse_byte_piece(text)
            if byte_val is None or byte_val in seen_bytes:
                raise ValueError(f"mirage tokenizer has invalid or duplicate byte piece {text!r}")
            seen_bytes.add(byte_val)
        pieces.append(text)
        scores.append(float(score))
        types.append(int(kind))
        offset += length
    if byte_fallback and len(seen_bytes) != 256:
        raise ValueError(
            f"mirage tokenizer enables byte_fallback with {len(seen_bytes)} byte pieces, expected 256"
        )
    return MirageTokenizer(
        pieces=tuple(pieces),
        scores=tuple(scores),
        types=tuple(types),
        pad_id=int(pad_id),
        eos_id=int(eos_id),
        bos_id=int(bos_id),
        unk_id=int(unk_id),
        add_dummy_prefix=add_dummy,
        byte_fallback=byte_fallback,
    )


_FLOAT_DTYPES = (_DTYPE_FP16, _DTYPE_FP32)
_WEIGHT_DTYPES = (_DTYPE_FP16, _DTYPE_FP32, _DTYPE_CODEBOOK)


def expected_record_count(cfg: MirageConfig) -> int:
    """Exact record count in ``mirage.cact`` computed without materializing the layout."""
    return (
        1
        + cfg.dec_layers * 27
        + 11
        + len(cfg.engram_sites) * 4
        + 2
        + cfg.dec_layers * 10
        + 3
        + (len(cfg.stem_channels) - 1) * 3
        + cfg.body_layers * 13
        + cfg.attn_layers * 15
        + 2
        + cfg.attn_layers
        + 36
        + 5
        + 3 * 3
        + cfg.reader_blocks * 4
        + 5
    )


def expected_record_schema(
    cfg: MirageConfig,
) -> list[tuple[str, int | None, str, tuple[int, ...] | None, tuple[int, ...]]]:
    """Canonical record order with expected ``(name, layer, transform, shape, allowed_dtypes)``."""
    d = cfg.dim
    q_dim = cfg.dec_q_heads * cfg.dec_qk_dim
    k_dim = cfg.dec_kv_heads * cfg.dec_qk_dim
    v_dim = cfg.dec_kv_heads * cfg.dec_v_dim
    lanes = cfg.lanes
    enc_q_dim = cfg.attn_heads * cfg.attn_qk_dim
    enc_k_dim = cfg.attn_kv_heads * cfg.attn_qk_dim
    enc_v_dim = cfg.attn_kv_heads * cfg.attn_v_dim
    enc_g_dim = cfg.attn_heads * cfg.attn_v_dim
    engram_rows = len(cfg.engram_orders) * cfg.engram_hashes * cfg.engram_slots

    entries: list[tuple[str, int | None, str, tuple[int, ...] | None, tuple[int, ...]]] = [
        ("embedding/embedding", None, "id", None, _WEIGHT_DTYPES),
    ]

    dec_block_specs = (
        ("dec/ZCRMSNorm_0/scale", "id", (d,), _FLOAT_DTYPES),
        ("dec/self_attn/q_proj/kernel", "T", (q_dim, d), _WEIGHT_DTYPES),
        ("dec/self_attn/k_proj/kernel", "T", (k_dim, d), _WEIGHT_DTYPES),
        ("dec/self_attn/v_proj/kernel", "T", (v_dim, d), _WEIGHT_DTYPES),
        ("dec/self_attn/q_taps", "id", (cfg.dec_taps, q_dim), _FLOAT_DTYPES),
        ("dec/self_attn/k_taps", "id", (cfg.dec_taps, k_dim), _FLOAT_DTYPES),
        ("dec/self_attn/v_taps", "id", (cfg.dec_taps, v_dim), _FLOAT_DTYPES),
        ("dec/self_attn/q_norm/scale", "id", (cfg.dec_qk_dim,), _FLOAT_DTYPES),
        ("dec/self_attn/k_norm/scale", "id", (cfg.dec_qk_dim,), _FLOAT_DTYPES),
        ("dec/self_attn/gate_proj/kernel", "T", (d, d), _WEIGHT_DTYPES),
        ("dec/self_attn/out_proj/kernel", "T", (d, d), _WEIGHT_DTYPES),
        ("dec/post_attn_norm/scale", "id", (d,), _FLOAT_DTYPES),
        ("dec/attn_gate", "id", (1,), _FLOAT_DTYPES),
        ("dec/pre_hada_norm/scale", "id", (d,), _FLOAT_DTYPES),
        ("dec/hadamard_mlp/d1", "id", (d,), _FLOAT_DTYPES),
        ("dec/hadamard_mlp/d2", "id", (d,), _FLOAT_DTYPES),
        ("dec/hadamard_mlp/b2", "id", (d,), _FLOAT_DTYPES),
        ("dec/hadamard_mlp/d3", "id", (d,), _FLOAT_DTYPES),
        ("dec/hadamard_mlp/d4", "id", (d,), _FLOAT_DTYPES),
        ("dec/hadamard_mlp/w1a", "id", (16, 16), _FLOAT_DTYPES),
        ("dec/hadamard_mlp/w1b", "id", (32, 32), _FLOAT_DTYPES),
        ("dec/hadamard_mlp/w2a", "id", (16, 16), _FLOAT_DTYPES),
        ("dec/hadamard_mlp/w2b", "id", (32, 32), _FLOAT_DTYPES),
        ("dec/hadamard_mlp/w3a", "id", (16, 16), _FLOAT_DTYPES),
        ("dec/hadamard_mlp/w3b", "id", (32, 32), _FLOAT_DTYPES),
        ("dec/hadamard_mlp/cond_v", "id", (d, 8), _FLOAT_DTYPES),
        ("dec/hadamard_mlp/cond_u", "id", (8, d), _FLOAT_DTYPES),
    )
    for layer in range(cfg.dec_layers):
        for name, tr, shape, dtypes in dec_block_specs:
            entries.append((name, layer, tr, shape, dtypes))

    entries.extend([
        ("stack/mhc_a_pre", None, "id", (cfg.dec_layers,), _FLOAT_DTYPES),
        ("stack/mhc_a_post", None, "id", (cfg.dec_layers,), _FLOAT_DTYPES),
        ("stack/mhc_a_res", None, "id", (cfg.dec_layers,), _FLOAT_DTYPES),
        ("stack/mhc_b_pre", None, "id", (cfg.dec_layers, lanes), _FLOAT_DTYPES),
        ("stack/mhc_b_post", None, "id", (cfg.dec_layers, lanes), _FLOAT_DTYPES),
        ("stack/mhc_b_res", None, "id", (cfg.dec_layers, lanes, lanes), _FLOAT_DTYPES),
        ("stack/mhc_phi_pre", None, "T12", (cfg.dec_layers * lanes, lanes * d), _WEIGHT_DTYPES),
        ("stack/mhc_phi_post", None, "T12", (cfg.dec_layers * lanes, lanes * d), _WEIGHT_DTYPES),
        (
            "stack/mhc_phi_res",
            None,
            "T12",
            (cfg.dec_layers * lanes * lanes, lanes * d),
            _WEIGHT_DTYPES,
        ),
        ("hada_perm1", None, "id", (d,), (_DTYPE_FP32,)),
        ("hada_perm2", None, "id", (d,), (_DTYPE_FP32,)),
    ])

    for site_idx in range(len(cfg.engram_sites)):
        entries.extend([
            (f"engrams_{site_idx}/embedding", None, "id", (engram_rows, ENGRAM_SUB_DIM), _WEIGHT_DTYPES),
            (f"engrams_{site_idx}/key_proj/kernel", None, "T", (d, d), _WEIGHT_DTYPES),
            (f"engrams_{site_idx}/value_proj/kernel", None, "T", (d, d), _WEIGHT_DTYPES),
            (f"engrams_{site_idx}/taps", None, "id", (ENGRAM_TAPS, d), _FLOAT_DTYPES),
        ])

    entries.extend([
        ("stack/final_norm/scale", None, "id", (d,), _FLOAT_DTYPES),
        ("vision_meta", None, "id", (36,), (_DTYPE_FP32,)),
    ])

    dec_cross_specs = (
        ("dec/cross_norm/scale", "id", (d,), _FLOAT_DTYPES),
        ("dec/cross_attn/q_proj/kernel", "T", (q_dim, d), _WEIGHT_DTYPES),
        ("dec/cross_attn/k_proj/kernel", "T", (q_dim, d), _WEIGHT_DTYPES),
        ("dec/cross_attn/v_proj/kernel", "T", (d, d), _WEIGHT_DTYPES),
        ("dec/cross_attn/gate_proj/kernel", "T", (d, d), _WEIGHT_DTYPES),
        ("dec/cross_attn/out_proj/kernel", "T", (d, d), _WEIGHT_DTYPES),
        ("dec/cross_attn/q_norm/scale", "id", (cfg.dec_qk_dim,), _FLOAT_DTYPES),
        ("dec/cross_attn/k_norm/scale", "id", (cfg.dec_qk_dim,), _FLOAT_DTYPES),
        ("dec/post_cross_norm/scale", "id", (d,), _FLOAT_DTYPES),
        ("dec/cross_gate", "id", (1,), _FLOAT_DTYPES),
    )
    for layer in range(cfg.dec_layers):
        for name, tr, shape, dtypes in dec_cross_specs:
            entries.append((name, layer, tr, shape, dtypes))

    c0 = cfg.stem_channels[0]
    entries.extend([
        ("pe_gate", None, "id", (1,), _FLOAT_DTYPES),
        ("stem/w0", None, "id", (27, c0), _FLOAT_DTYPES),
        ("stem/norm_0/scale", None, "id", (c0,), _FLOAT_DTYPES),
    ])
    for stage in range(1, len(cfg.stem_channels)):
        c_in, c_out = cfg.stem_channels[stage - 1], cfg.stem_channels[stage]
        entries.extend([
            (f"stem/dw_{stage}", None, "id", (9, c_in), _FLOAT_DTYPES),
            (f"stem/pw_{stage}/kernel", None, "id", (c_in, c_out), _FLOAT_DTYPES),
            (f"stem/norm_{stage}/scale", None, "id", (c_out,), _FLOAT_DTYPES),
        ])

    for layer in range(cfg.body_layers):
        p = f"body_{layer}/"
        entries.extend([
            (p + "mix_norm/scale", None, "id", (d,), _FLOAT_DTYPES),
            (p + "mix/dw_value", None, "id", (9, d), _FLOAT_DTYPES),
            (p + "mix/b_value", None, "id", (d,), _FLOAT_DTYPES),
            (p + "mix/dw_gate", None, "id", (9, d), _FLOAT_DTYPES),
            (p + "mix/b_gate", None, "id", (d,), _FLOAT_DTYPES),
            (p + "mix/dw_down", None, "id", (9, d), _FLOAT_DTYPES),
            (p + "hconv_norm/scale", None, "id", (d,), _FLOAT_DTYPES),
            (p + "hconv/gate_conv", None, "id", (d, cfg.hconv_kernel), _FLOAT_DTYPES),
            (p + "hconv/gate_bias", None, "id", (d,), _FLOAT_DTYPES),
            (p + "hconv/value_conv", None, "id", (d, cfg.hconv_kernel), _FLOAT_DTYPES),
            (p + "hconv/out_conv", None, "id", (d, cfg.hconv_kernel), _FLOAT_DTYPES),
            (p + "grn/gamma", None, "id", (d,), _FLOAT_DTYPES),
            (p + "grn/beta", None, "id", (d,), _FLOAT_DTYPES),
        ])

    for layer in range(cfg.attn_layers):
        p = f"top_{layer}/"
        entries.extend([
            (p + "attn_norm/scale", None, "id", (d,), _FLOAT_DTYPES),
            (p + "self_attn/q_proj/kernel", None, "T", (enc_q_dim, d), _WEIGHT_DTYPES),
            (p + "self_attn/k_proj/kernel", None, "T", (enc_k_dim, d), _WEIGHT_DTYPES),
            (p + "self_attn/v_proj/kernel", None, "T", (enc_v_dim, d), _WEIGHT_DTYPES),
            (p + "self_attn/gate_proj/kernel", None, "T", (enc_g_dim, d), _WEIGHT_DTYPES),
            (p + "self_attn/out_proj/kernel", None, "T", (d, enc_g_dim), _WEIGHT_DTYPES),
            (p + "self_attn/q_norm/scale", None, "id", (cfg.attn_qk_dim,), _FLOAT_DTYPES),
            (p + "self_attn/k_norm/scale", None, "id", (cfg.attn_qk_dim,), _FLOAT_DTYPES),
            (p + "post_attn_norm/scale", None, "id", (d,), _FLOAT_DTYPES),
            (p + "attn_gate", None, "id", (1,), _FLOAT_DTYPES),
            (p + "hconv_norm/scale", None, "id", (d,), _FLOAT_DTYPES),
            (p + "hconv/gate_conv", None, "id", (d, cfg.hconv_kernel), _FLOAT_DTYPES),
            (p + "hconv/gate_bias", None, "id", (d,), _FLOAT_DTYPES),
            (p + "hconv/value_conv", None, "id", (d, cfg.hconv_kernel), _FLOAT_DTYPES),
            (p + "hconv/out_conv", None, "id", (d, cfg.hconv_kernel), _FLOAT_DTYPES),
        ])

    dd = cfg.dense_dim
    entries.extend([
        ("enc_norm/scale", None, "id", (d,), _FLOAT_DTYPES),
        ("registers", None, "id", (cfg.registers, d), _FLOAT_DTYPES),
    ])
    for layer in range(cfg.attn_layers):
        entries.append((f"level_norm_{layer}/scale", None, "id", (d,), _FLOAT_DTYPES))
    entries.extend([
        ("level_gates", None, "id", (cfg.attn_layers, d), _FLOAT_DTYPES),
        ("dense/coarse/kernel", None, "id", (d, dd), _FLOAT_DTYPES),
        ("dense/fine/kernel", None, "id", (cfg.stem_channels[2], dd), _FLOAT_DTYPES),
        ("dense/mid/kernel", None, "id", (cfg.stem_channels[3], dd), _FLOAT_DTYPES),
        ("dense/neck_norm/scale", None, "id", (dd,), _FLOAT_DTYPES),
        ("dense/neck_dw", None, "id", (9, dd), _FLOAT_DTYPES),
        ("dense/neck_pw/kernel", None, "id", (dd, dd), _FLOAT_DTYPES),
    ])
    for idx in range(3):
        entries.extend([
            (f"dense/block_norm_{idx}/scale", None, "id", (dd,), _FLOAT_DTYPES),
            (f"dense/dw_{idx}", None, "id", (9, dd), _FLOAT_DTYPES),
            (f"dense/pw_{idx}/kernel", None, "id", (dd, dd), _FLOAT_DTYPES),
        ])
    entries.extend([
        ("dense/final_norm/scale", None, "id", (dd,), _FLOAT_DTYPES),
        ("dense/out/kernel", None, "id", (dd, 10), _FLOAT_DTYPES),
        ("dense/bias", None, "id", (10,), _FLOAT_DTYPES),
        ("dense/edge/kernel", None, "id", (64, dd), _FLOAT_DTYPES),
    ])
    for prefix, proj in (("proto", "protos"), ("coef", "coef")):
        for idx in range(2):
            entries.extend([
                (f"dense/{prefix}_norm_{idx}/scale", None, "id", (dd,), _FLOAT_DTYPES),
                (f"dense/{prefix}_dw_{idx}", None, "id", (9, dd), _FLOAT_DTYPES),
                (f"dense/{prefix}_pw_{idx}/kernel", None, "id", (dd, dd), _FLOAT_DTYPES),
            ])
        entries.extend([
            (f"dense/{prefix}_final_norm/scale", None, "id", (dd,), _FLOAT_DTYPES),
            (f"dense/{proj}/kernel", None, "id", (dd, 32), _FLOAT_DTYPES),
        ])

    entries.extend([
        ("slot_proj/kernel", None, "id", (dd + 64, d), _FLOAT_DTYPES),
        ("slot_norm/scale", None, "id", (d,), _FLOAT_DTYPES),
        ("slot_pool/kernel", None, "T", (d, d), _WEIGHT_DTYPES),
        ("reader/w0", None, "id", (27, 32), _FLOAT_DTYPES),
        ("reader/stage_norm_0/scale", None, "id", (32,), _FLOAT_DTYPES),
    ])
    reader_channels = (32, 64, 128, 384)
    for stage in range(3):
        c_in, c_out = reader_channels[stage], reader_channels[stage + 1]
        entries.extend([
            (f"reader/dw_{stage}", None, "id", (9, c_in), _FLOAT_DTYPES),
            (f"reader/pw_{stage}/kernel", None, "T", (c_out, c_in), _WEIGHT_DTYPES),
            (f"reader/stage_norm_{stage + 1}/scale", None, "id", (c_out,), _FLOAT_DTYPES),
        ])
    for block in range(cfg.reader_blocks):
        entries.extend([
            (f"reader/norm_{block}/scale", None, "id", (384,), _FLOAT_DTYPES),
            (f"reader/mix_{block}", None, "id", (5, 384), _FLOAT_DTYPES),
            (f"reader/up_{block}/kernel", None, "T", (768, 384), _WEIGHT_DTYPES),
            (f"reader/down_{block}/kernel", None, "T", (384, 384), _WEIGHT_DTYPES),
        ])
    entries.extend([
        ("reader/final_norm/scale", None, "id", (384,), _FLOAT_DTYPES),
        ("reader/out/kernel", None, "T", None, _WEIGHT_DTYPES),
        ("reader/out/bias", None, "id", None, _FLOAT_DTYPES),
        ("reader_charset", None, "id", None, (_DTYPE_FP32,)),
        ("tokenizer", None, "id", (), (_DTYPE_BYTES,)),
    ])
    return entries


def expected_record_layout(cfg: MirageConfig) -> list[tuple[str, int | None, str]]:
    """Canonical record order in ``mirage.cact``: ``(name, layer, transform)``."""
    return [(name, layer, tr) for name, layer, tr, _, _ in expected_record_schema(cfg)]


def fwht_last_axis(array: np.ndarray) -> np.ndarray:
    """In-place-equivalent unnormalized Walsh-Hadamard transform along the last axis."""
    out = np.array(array, dtype=np.float32, copy=True)
    width = out.shape[-1]
    if width <= 0 or (width & (width - 1)) != 0:
        raise ValueError(f"fwht width must be a power of two, got {width}")
    step = 1
    while step < width:
        view = out.reshape(*out.shape[:-1], -1, 2, step)
        left = view[..., 0, :].copy()
        right = view[..., 1, :].copy()
        view[..., 0, :] = left + right
        view[..., 1, :] = left - right
        step <<= 1
    return out


def _validate_record_payload_geometry(
    rec: CactRecord, label: str, valid_bits: tuple[int, ...] = (2, 3, 4)
) -> None:
    if rec.dtype == _DTYPE_BYTES:
        if rec.nbytes == 0:
            raise ValueError(f"mirage.cact bytes record {label} is empty")
        return
    if not rec.shape or any(dim <= 0 for dim in rec.shape):
        raise ValueError(f"mirage.cact record {label} has non-positive shape {rec.shape}")
    numel = int(math.prod(rec.shape))
    if numel > _MAX_TENSOR_ELEMENTS:
        raise ValueError(
            f"mirage.cact record {label} element count {numel} exceeds limit {_MAX_TENSOR_ELEMENTS}"
        )
    if rec.dtype == _DTYPE_FP16:
        expected = numel * 2
        if rec.nbytes != expected:
            raise ValueError(
                f"mirage.cact FP16 record {label} has {rec.nbytes} bytes, expected {expected}"
            )
        return
    if rec.dtype == _DTYPE_FP32:
        expected = numel * 4
        if rec.nbytes != expected:
            raise ValueError(
                f"mirage.cact FP32 record {label} has {rec.nbytes} bytes, expected {expected}"
            )
        return
    if rec.dtype == _DTYPE_CODEBOOK:
        if len(rec.shape) < 2:
            raise ValueError(
                f"mirage.cact codebook record {label} requires rank >= 2, got {rec.shape}"
            )
        if (
            rec.bits not in valid_bits
            or rec.group <= 0
            or rec.group > _MAX_CODEBOOK_GROUP
            or (rec.group & (rec.group - 1)) != 0
        ):
            raise ValueError(f"unsupported codebook spec bits={rec.bits}, group={rec.group}")
        rows = int(rec.shape[0])
        cols = int(math.prod(rec.shape[1:]))
        in_pad = math.ceil(cols / rec.group) * rec.group
        if rows * in_pad > _MAX_TENSOR_ELEMENTS:
            raise ValueError(
                f"mirage.cact codebook record {label} padded element count {rows * in_pad} "
                f"exceeds limit {_MAX_TENSOR_ELEMENTS}"
            )
        if (in_pad * rec.bits) % 8 != 0:
            raise ValueError(
                f"mirage.cact codebook record {label} row bit width {in_pad * rec.bits} is not byte-aligned"
            )
        num_groups = in_pad // rec.group
        expected = rows * ((in_pad * rec.bits) // 8) + rows * num_groups * 2
        if rec.nbytes != expected:
            raise ValueError(
                f"mirage.cact codebook record {label} has {rec.nbytes} bytes, expected {expected}"
            )
        return
    raise ValueError(f"unsupported mirage.cact record dtype={rec.dtype}")


class CactArchive:
    """Parsed ``mirage.cact`` archive with on-demand FP32 dequantization."""

    def __init__(self, path: Path, cfg: MirageConfig) -> None:
        self._path = Path(path)
        self._raw: bytes | None = None
        self._fd: int | None = os.open(self._path, os.O_RDONLY)
        try:
            file_size = os.fstat(self._fd).st_size
            if file_size < _HEADER_BYTES:
                raise ValueError(f"mirage.cact is truncated: {file_size} bytes")
            hdr_bytes = self._read_slice(0, _HEADER_BYTES)
            header = struct.unpack_from(f"<{_HEADER_INTS}I", hdr_bytes, 0)
            num_records = header[1]
            codebook_len = header[2]
            expected_count = expected_record_count(cfg)
            if num_records != expected_count:
                raise ValueError(
                    f"mirage.cact has {num_records} records, expected {expected_count} for config"
                )
            cb_end = _HEADER_BYTES + codebook_len * 4
            table_end = cb_end + num_records * _RECORD_BYTES
            if codebook_len < 28 or codebook_len > 1024 or table_end > file_size:
                raise ValueError("mirage.cact header/record table exceeds file length")
            cb_raw = self._read_slice(_HEADER_BYTES, codebook_len * 4)
            table_raw = self._read_slice(cb_end, num_records * _RECORD_BYTES)

            schema = expected_record_schema(cfg)
            cb_all = np.frombuffer(cb_raw, dtype="<f4", count=codebook_len)
            if not np.all(np.isfinite(cb_all[:28])):
                raise ValueError("mirage.cact codebook contains non-finite values")
            self._codebooks = {
                2: cb_all[0:4].copy(),
                3: cb_all[4:12].copy(),
                4: cb_all[12:28].copy(),
            }
            self._records: dict[tuple[str, int | None], tuple[CactRecord, str]] = {}
            self._used: set[tuple[str, int | None]] = set()
            spans: list[tuple[int, int, str]] = []

            for index, (name, layer, tr, expected_shape, allowed_dtypes) in enumerate(schema):
                rec_off = index * _RECORD_BYTES
                dtype, ndim = table_raw[rec_off], table_raw[rec_off + 1]
                if ndim > 4:
                    raise ValueError(f"mirage.cact record {index} has invalid ndim={ndim}")
                shape = struct.unpack_from(f"<{ndim}I", table_raw, rec_off + 4)
                offset, nbytes = struct.unpack_from("<QQ", table_raw, rec_off + 20)
                group, bits = struct.unpack_from("<II", table_raw, rec_off + 36)
                if offset < table_end or offset + nbytes > file_size:
                    raise ValueError(f"mirage.cact record {index} ({name}) exceeds file bounds")
                if dtype not in allowed_dtypes:
                    raise ValueError(
                        f"mirage.cact record {index} ({name}) has dtype={dtype}, "
                        f"expected one of {allowed_dtypes}"
                    )
                if expected_shape is not None and shape != expected_shape:
                    raise ValueError(
                        f"mirage.cact record {index} ({name}) has shape {shape}, "
                        f"expected {expected_shape}"
                    )
                rec = CactRecord(dtype, shape, offset, nbytes, group, bits)
                _validate_record_payload_geometry(rec, f"{index} ({name})")
                spans.append((offset, offset + nbytes, name))
                self._records[(name, layer)] = (rec, tr)

            spans.sort()
            for prev, cur in zip(spans, spans[1:]):
                if prev[1] > cur[0]:
                    raise ValueError(
                        f"mirage.cact records {prev[2]!r} and {cur[2]!r} have overlapping payloads"
                    )

            emb_rec, _ = self._records[("embedding/embedding", None)]
            if (
                len(emb_rec.shape) != 2
                or emb_rec.shape[1] != cfg.dim
                or emb_rec.shape[0] <= cfg.max_slots
                or emb_rec.shape[0] > _MAX_VOCAB_SIZE
            ):
                raise ValueError(
                    f"mirage.cact embedding/embedding shape {emb_rec.shape} is invalid for "
                    f"dim={cfg.dim}, max_slots={cfg.max_slots}, max_vocab={_MAX_VOCAB_SIZE}"
                )
            tok_rec, _ = self._records[("tokenizer", None)]
            if tok_rec.nbytes < 24 or tok_rec.nbytes > _MAX_TOKENIZER_BYTES:
                raise ValueError(
                    f"mirage.cact tokenizer payload size {tok_rec.nbytes} exceeds bounds "
                    f"[24, {_MAX_TOKENIZER_BYTES}]"
                )
            tok_hdr = self._read_slice(tok_rec.offset, 24)
            n_tok = struct.unpack_from("<I", tok_hdr, 0)[0]
            if n_tok == 0 or n_tok > _MAX_TOKENIZER_PIECES:
                raise ValueError(
                    f"mirage tokenizer header piece count {n_tok} must be in [1, {_MAX_TOKENIZER_PIECES}]"
                )
            expected_vocab = n_tok + cfg.max_slots
            if emb_rec.shape != (expected_vocab, cfg.dim):
                raise ValueError(
                    f"mirage.cact embedding/embedding has shape {emb_rec.shape}, "
                    f"expected {(expected_vocab, cfg.dim)}"
                )
            self.tokenizer = parse_tokenizer_blob(self.raw_bytes("tokenizer"))

            charset_rec, _ = self._records[("reader_charset", None)]
            if len(charset_rec.shape) != 1 or charset_rec.shape[0] <= 0:
                raise ValueError(f"mirage.cact reader_charset has invalid shape {charset_rec.shape}")
            reader_classes = charset_rec.shape[0] + 1
            out_k_rec, _ = self._records[("reader/out/kernel", None)]
            out_b_rec, _ = self._records[("reader/out/bias", None)]
            if out_k_rec.shape != (reader_classes, 384) or out_b_rec.shape != (reader_classes,):
                raise ValueError(
                    f"mirage.cact reader output shapes {out_k_rec.shape}/{out_b_rec.shape} "
                    f"do not match reader_charset size {charset_rec.shape[0]}"
                )
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        fd = getattr(self, "_fd", None)
        if fd is not None:
            self._fd = None
            os.close(fd)

    def __enter__(self) -> CactArchive:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def record_shape(self, name: str, layer: int | None = None) -> tuple[int, ...]:
        key = (name, layer)
        if key not in self._records:
            raise KeyError(f"mirage.cact is missing record {key}")
        return self._records[key][0].shape

    def _read_slice(self, offset: int, nbytes: int) -> bytes:
        if self._raw is not None:
            out = self._raw[offset : offset + nbytes]
            if len(out) != nbytes:
                raise ValueError(f"mirage.cact slice [{offset}:{offset + nbytes}] truncated")
            return out
        if self._fd is None:
            raise ValueError("mirage.cact archive has been closed")
        chunks: list[bytes] = []
        remaining = nbytes
        pos = offset
        while remaining > 0:
            chunk = os.pread(self._fd, remaining, pos)
            if not chunk:
                raise ValueError(
                    f"mirage.cact short read at offset {pos}: missing {remaining} of {nbytes} bytes"
                )
            chunks.append(chunk)
            pos += len(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def raw_bytes(self, name: str, layer: int | None = None) -> bytes:
        key = (name, layer)
        if key not in self._records:
            raise KeyError(f"mirage.cact is missing record {key}")
        self._used.add(key)
        rec, _ = self._records[key]
        return self._read_slice(rec.offset, rec.nbytes)

    def _dequantize(self, rec: CactRecord, label: str = "") -> np.ndarray:
        _validate_record_payload_geometry(rec, label, tuple(self._codebooks.keys()))
        payload = self._read_slice(rec.offset, rec.nbytes)
        if len(payload) != rec.nbytes:
            raise ValueError(f"mirage.cact record {label} payload truncated")
        numel = int(math.prod(rec.shape))
        if rec.dtype == _DTYPE_FP16:
            out = (
                np.frombuffer(payload, dtype="<f2", count=numel)
                .astype(np.float32)
                .reshape(rec.shape)
            )
            if not np.all(np.isfinite(out)):
                raise ValueError(f"mirage.cact FP16 record {label} contains non-finite values")
            return out
        if rec.dtype == _DTYPE_FP32:
            out = (
                np.frombuffer(payload, dtype="<f4", count=numel)
                .astype(np.float32)
                .reshape(rec.shape)
                .copy()
            )
            if not np.all(np.isfinite(out)):
                raise ValueError(f"mirage.cact FP32 record {label} contains non-finite values")
            return out
        if rec.dtype == _DTYPE_CODEBOOK:
            rows = int(rec.shape[0])
            cols = int(math.prod(rec.shape[1:]))
            in_pad = math.ceil(cols / rec.group) * rec.group
            num_groups = in_pad // rec.group
            row_bytes = (in_pad * rec.bits) // 8
            packed_bytes = rows * row_bytes
            norms = (
                np.frombuffer(payload, dtype="<f2", count=rows * num_groups, offset=packed_bytes)
                .astype(np.float32)
                .reshape(rows, num_groups)
            )
            if not np.all(np.isfinite(norms)):
                raise ValueError(f"mirage.cact codebook record {label} has non-finite scales")
            packed = np.frombuffer(payload, dtype="<u1", count=packed_bytes, offset=0).reshape(
                rows, row_bytes
            )
            cb = self._codebooks[rec.bits]
            mask = (1 << rec.bits) - 1
            decoded = np.empty((rows, in_pad), dtype=np.float32)
            for col in range(in_pad):
                bit = col * rec.bits
                byte_idx = bit >> 3
                shift = bit & 7
                val = packed[:, byte_idx].astype(np.uint16)
                if shift + rec.bits > 8:
                    val |= packed[:, byte_idx + 1].astype(np.uint16) << 8
                decoded[:, col] = cb[(val >> shift) & mask]
            scaled = decoded.reshape(rows, num_groups, rec.group) * (
                norms[:, :, None] / math.sqrt(rec.group)
            )
            unrotated = fwht_last_axis(scaled).reshape(rows, in_pad)[:, :cols]
            out = unrotated.reshape(rec.shape)
            if not np.all(np.isfinite(out)):
                raise ValueError(f"mirage.cact codebook record {label} overflowed to non-finite")
            return out
        raise ValueError(f"unsupported mirage.cact record dtype={rec.dtype}")

    def tensor(self, name: str, layer: int | None = None) -> np.ndarray:
        """Return raw record tensor as FP32 without applying transpose metadata."""
        key = (name, layer)
        if key not in self._records:
            raise KeyError(f"mirage.cact is missing tensor {key}")
        self._used.add(key)
        rec, _ = self._records[key]
        return self._dequantize(rec, label=str(key))

    def linear(self, name: str, layer: int | None = None) -> np.ndarray:
        """Return a 2D linear weight in ``[out_features, in_features]`` FP32 layout."""
        key = (name, layer)
        if key not in self._records:
            raise KeyError(f"mirage.cact is missing linear tensor {key}")
        self._used.add(key)
        rec, tr = self._records[key]
        arr = self._dequantize(rec, label=str(key))
        if arr.ndim != 2:
            raise ValueError(f"mirage linear tensor {key} must be 2D, got {arr.shape}")
        if tr == "T":
            return np.ascontiguousarray(arr, dtype=np.float32)
        return np.ascontiguousarray(arr.T, dtype=np.float32)

    def check_all_used(self, ignored_prefixes: tuple[str, ...]) -> None:
        unused = sorted(
            f"{name}@{layer}" if layer is not None else name
            for (name, layer) in self._records
            if (name, layer) not in self._used and not name.startswith(ignored_prefixes)
        )
        if unused:
            raise ValueError("mirage archive has unused tensors: " + ", ".join(unused))
