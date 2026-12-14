# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent NumPy/FP32 reference implementation for Mirage checkpoints.

Mirrors the unmodified Mirage forward mathematics (unfolded sequency Walsh
HConvGLU, FP64 Sinkhorn, CenterNet proposals, FNV-1a engram hashing, 3-tap GQA
self-attention, visual cross-attention, and learned Hadamard MLP) directly from
``mirage.cact`` so the TensorRT build is checked against an independent oracle.
"""

from __future__ import annotations

import math
import os
import re
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from .. import config as config_module
from ..config import ENGRAM_DILATION, ENGRAM_PRIME, ENGRAM_SEED, ENGRAM_TAPS, RMS_EPS

# Pinned ground-truth outputs captured directly from the official upstream
# Cactus-Compute/cactus runtime (libcactus.so 4.2.2) on the repo fixtures so
# parity cannot pass if both builder and reference share a decode/weight bug.
UPSTREAM_GOLDENS: dict[tuple[str, str], dict] = {
    ("data/test_img.jpeg", "en"): {
        "required_substrings": (
            "white sedan",
            "mountain",
            "type=sedan",
        ),
        "expected_bboxes": (
            ("E1 cloud @sky *", [14, 27, 909, 350]),
            ("E2 mountain @background *", [8, 29, 994, 392]),
            ("E4 shrub @roadside *", [0, 419, 43, 503]),
            ("E5 car @center *", [427, 277, 930, 906]),
        ),
        "max_box_diff": 3,
    },
    ("data/test_img.jpeg", "de"): {
        "required_substrings": (
            "white sedan",
            "dirt road",
        ),
        "expected_bboxes": (),
        "max_box_diff": 3,
    },
    ("data/park-sign.png", "en"): {
        "required_substrings": (
            "black bold text logo centered on white",
            "text logo",
            "bold sans-serif",
        ),
        "expected_bboxes": (
            ("E1 text logo @center *", [273, 345, 745, 627]),
        ),
        "max_box_diff": 0,
    },
}


def verify_upstream_golden(image_key: str, language: str, text: str) -> None:
    """Assert decoded output matches pinned official libcactus.so 4.2.2 ground truth."""
    golden = UPSTREAM_GOLDENS.get((image_key, language))
    if golden is None:
        raise KeyError(f"missing pinned upstream golden for ({image_key!r}, {language!r})")
    lower = text.lower()
    for needle in golden["required_substrings"]:
        if needle.lower() not in lower:
            raise AssertionError(
                f"mirage output for ({image_key}, {language}) missed upstream golden "
                f"substring {needle!r}; got {text[:240]!r}"
            )
    tol = int(golden["max_box_diff"])
    for anchor, expected_box in golden["expected_bboxes"]:
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(anchor)}\[(\d+),(\d+),(\d+),(\d+)\]",
            re.IGNORECASE,
        )
        match = pattern.search(text)
        if match is None:
            raise AssertionError(
                f"mirage output for ({image_key}, {language}) missed grounded anchor "
                f"{anchor!r} for bbox {expected_box}; got {text[:320]!r}"
            )
        found_box = [int(v) for v in match.groups()]
        if max(abs(a - b) for a, b in zip(found_box, expected_box)) > tol:
            raise AssertionError(
                f"mirage output for ({image_key}, {language}) anchor {anchor!r} bbox "
                f"{found_box} differed from upstream golden {expected_box} (tol={tol})"
            )


def _make_walsh_f32(n: int = 512) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    order = np.argsort(np.sum(np.diff(h, axis=1) != 0, axis=1), kind="stable")
    return (h[order] / math.sqrt(n)).astype(np.float32)


_WALSH_F32 = _make_walsh_f32(512)


class _IndependentTokenizer:
    """Self-contained BPE tokenizer parsed directly from the archive blob."""

    def __init__(self, blob: bytes) -> None:
        n_tok, pad_id, eos_id, bos_id, unk_id = struct.unpack_from("<5I", blob, 0)
        self.pad_id = int(pad_id)
        self.eos_id = int(eos_id)
        self.bos_id = int(bos_id)
        self.unk_id = int(unk_id)
        self.add_dummy_prefix = blob[20] == 1
        self.byte_fallback = blob[21] == 1
        pieces, scores, types = [], [], []
        off = 24
        for _ in range(n_tok):
            sc, tp, ln = struct.unpack_from("<fBH", blob, off)
            off += 7
            pieces.append(blob[off : off + ln].decode("utf-8"))
            scores.append(float(sc))
            types.append(int(tp))
            off += ln
        self.pieces = tuple(pieces)
        self.scores = tuple(scores)
        self.types = tuple(types)
        self._p2id = {p: i for i, p in enumerate(pieces)}
        self._byte_id = {int(p[3:5], 16): i for i, p in enumerate(pieces) if types[i] == 4}
        self._markers = sorted((p for i, p in enumerate(pieces) if types[i] == 3), key=len, reverse=True)

    @property
    def size(self) -> int:
        return len(self.pieces)

    def piece_id(self, piece: str) -> int:
        return self._p2id[piece]

    def encode(self, text: str) -> list[int]:
        esc = text.replace(" ", "\u2581")
        if self.add_dummy_prefix and not any(esc.startswith(m) for m in self._markers):
            esc = "\u2581" + esc

        def bpe(seg: str) -> list[int]:
            syms = list(seg)
            while len(syms) > 1:
                best, bj = -1e30, -1
                for j in range(len(syms) - 1):
                    idx = self._p2id.get(syms[j] + syms[j + 1])
                    if idx is not None and self.scores[idx] > best:
                        best, bj = self.scores[idx], j
                if bj < 0:
                    break
                syms[bj : bj + 2] = [syms[bj] + syms[bj + 1]]
            out: list[int] = []
            for s in syms:
                idx = self._p2id.get(s)
                if idx is not None:
                    out.append(idx)
                elif self.byte_fallback:
                    for b in s.encode("utf-8"):
                        out.append(self._byte_id[b])
                else:
                    out.append(self.unk_id)
            return out

        ids: list[int] = []
        buf = ""
        pos = 0
        while pos < len(esc):
            hit = next((m for m in self._markers if esc.startswith(m, pos)), None)
            if hit is not None:
                if buf:
                    ids.extend(bpe(buf))
                    buf = ""
                ids.append(self._p2id[hit])
                pos += len(hit)
            else:
                buf += esc[pos]
                pos += 1
        if buf:
            ids.extend(bpe(buf))
        return ids


_MAX_REF_ARCHIVE_BYTES = 256 * 1024 * 1024
_MAX_REF_RECORD_BYTES = 64 * 1024 * 1024


class _IndependentCactReader:
    """Self-contained ``mirage.cact`` reader decoupled from builder ``cact.py``."""

    def __init__(self, path: Path, cfg: config_module.MirageConfig) -> None:
        self._fd: int | None = os.open(path, os.O_RDONLY)
        try:
            file_size = os.fstat(self._fd).st_size
            if file_size < 196 or file_size > _MAX_REF_ARCHIVE_BYTES:
                raise ValueError(
                    f"reference mirage.cact size {file_size} outside [196, {_MAX_REF_ARCHIVE_BYTES}]"
                )
            hdr = struct.unpack_from("<48I", self._pread_exact(0, 196), 0)
            n_rec, cb_len = hdr[1], hdr[2]
            names = self._names(cfg)
            if n_rec != len(names):
                raise ValueError(f"reference reader expected {len(names)} records, found {n_rec}")
            table_off = 196 + cb_len * 4
            table_end = table_off + n_rec * 44
            if cb_len < 28 or cb_len > 1024 or table_end > file_size:
                raise ValueError("reference mirage.cact header/record table exceeds file length")
            cb = np.frombuffer(self._pread_exact(196, cb_len * 4), dtype="<f4", count=cb_len)
            self._cb = {2: cb[0:4].copy(), 3: cb[4:12].copy(), 4: cb[12:28].copy()}
            table = self._pread_exact(table_off, n_rec * 44)
            self._recs: dict[
                tuple[str, int | None], tuple[int, tuple[int, ...], int, int, int, int, str]
            ] = {}
            for idx, (name, layer, tr) in enumerate(names):
                ro = idx * 44
                dt, nd = table[ro], table[ro + 1]
                if nd > 4:
                    raise ValueError(f"reference record {idx} has invalid ndim={nd}")
                shape = struct.unpack_from(f"<{nd}I", table, ro + 4)
                boff, nbytes = struct.unpack_from("<QQ", table, ro + 20)
                grp, bits = struct.unpack_from("<II", table, ro + 36)
                if boff < table_end or boff + nbytes > file_size or nbytes > _MAX_REF_RECORD_BYTES:
                    raise ValueError(f"reference record {idx} ({name}) exceeds bounds")
                self._recs[(name, layer)] = (dt, shape, boff, nbytes, grp, bits, tr)
            _, _, boff, nbytes, _, _, _ = self._recs[("tokenizer", None)]
            self.tokenizer = _IndependentTokenizer(self._pread_exact(boff, nbytes))
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        fd = getattr(self, "_fd", None)
        if fd is not None:
            self._fd = None
            os.close(fd)

    def __del__(self) -> None:
        self.close()

    def _pread_exact(self, offset: int, nbytes: int) -> bytes:
        if self._fd is None:
            raise ValueError("reference archive is closed")
        chunks: list[bytes] = []
        pos = offset
        remaining = nbytes
        while remaining > 0:
            chunk = os.pread(self._fd, remaining, pos)
            if not chunk:
                raise ValueError(f"reference short read at offset {pos}")
            chunks.append(chunk)
            pos += len(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    @staticmethod
    def _names(cfg: config_module.MirageConfig) -> list[tuple[str, int | None, str]]:
        out: list[tuple[str, int | None, str]] = [("embedding/embedding", None, "id")]
        dec_self = (
            ("dec/ZCRMSNorm_0/scale", "id"), ("dec/self_attn/q_proj/kernel", "T"),
            ("dec/self_attn/k_proj/kernel", "T"), ("dec/self_attn/v_proj/kernel", "T"),
            ("dec/self_attn/q_taps", "id"), ("dec/self_attn/k_taps", "id"),
            ("dec/self_attn/v_taps", "id"), ("dec/self_attn/q_norm/scale", "id"),
            ("dec/self_attn/k_norm/scale", "id"), ("dec/self_attn/gate_proj/kernel", "T"),
            ("dec/self_attn/out_proj/kernel", "T"), ("dec/post_attn_norm/scale", "id"),
            ("dec/attn_gate", "id"), ("dec/pre_hada_norm/scale", "id"),
            ("dec/hadamard_mlp/d1", "id"), ("dec/hadamard_mlp/d2", "id"),
            ("dec/hadamard_mlp/b2", "id"), ("dec/hadamard_mlp/d3", "id"),
            ("dec/hadamard_mlp/d4", "id"), ("dec/hadamard_mlp/w1a", "id"),
            ("dec/hadamard_mlp/w1b", "id"), ("dec/hadamard_mlp/w2a", "id"),
            ("dec/hadamard_mlp/w2b", "id"), ("dec/hadamard_mlp/w3a", "id"),
            ("dec/hadamard_mlp/w3b", "id"), ("dec/hadamard_mlp/cond_v", "id"),
            ("dec/hadamard_mlp/cond_u", "id"),
        )
        for l in range(cfg.dec_layers):
            out.extend((n, l, t) for n, t in dec_self)
        out.extend([
            ("stack/mhc_a_pre", None, "id"), ("stack/mhc_a_post", None, "id"),
            ("stack/mhc_a_res", None, "id"), ("stack/mhc_b_pre", None, "id"),
            ("stack/mhc_b_post", None, "id"), ("stack/mhc_b_res", None, "id"),
            ("stack/mhc_phi_pre", None, "T12"), ("stack/mhc_phi_post", None, "T12"),
            ("stack/mhc_phi_res", None, "T12"), ("hada_perm1", None, "id"),
            ("hada_perm2", None, "id"),
        ])
        for s in range(len(cfg.engram_sites)):
            out.extend([
                (f"engrams_{s}/embedding", None, "id"),
                (f"engrams_{s}/key_proj/kernel", None, "T"),
                (f"engrams_{s}/value_proj/kernel", None, "T"),
                (f"engrams_{s}/taps", None, "id"),
            ])
        out.extend([("stack/final_norm/scale", None, "id"), ("vision_meta", None, "id")])
        dec_cross = (
            ("dec/cross_norm/scale", "id"), ("dec/cross_attn/q_proj/kernel", "T"),
            ("dec/cross_attn/k_proj/kernel", "T"), ("dec/cross_attn/v_proj/kernel", "T"),
            ("dec/cross_attn/gate_proj/kernel", "T"), ("dec/cross_attn/out_proj/kernel", "T"),
            ("dec/cross_attn/q_norm/scale", "id"), ("dec/cross_attn/k_norm/scale", "id"),
            ("dec/post_cross_norm/scale", "id"), ("dec/cross_gate", "id"),
        )
        for l in range(cfg.dec_layers):
            out.extend((n, l, t) for n, t in dec_cross)
        out.extend([("pe_gate", None, "id"), ("stem/w0", None, "id"), ("stem/norm_0/scale", None, "id")])
        for st in range(1, len(cfg.stem_channels)):
            out.extend([
                (f"stem/dw_{st}", None, "id"),
                (f"stem/pw_{st}/kernel", None, "id"),
                (f"stem/norm_{st}/scale", None, "id"),
            ])
        for l in range(cfg.body_layers):
            p = f"body_{l}/"
            out.extend([
                (p + "mix_norm/scale", None, "id"), (p + "mix/dw_value", None, "id"),
                (p + "mix/b_value", None, "id"), (p + "mix/dw_gate", None, "id"),
                (p + "mix/b_gate", None, "id"), (p + "mix/dw_down", None, "id"),
                (p + "hconv_norm/scale", None, "id"), (p + "hconv/gate_conv", None, "id"),
                (p + "hconv/gate_bias", None, "id"), (p + "hconv/value_conv", None, "id"),
                (p + "hconv/out_conv", None, "id"), (p + "grn/gamma", None, "id"),
                (p + "grn/beta", None, "id"),
            ])
        for l in range(cfg.attn_layers):
            p = f"top_{l}/"
            out.extend([
                (p + "attn_norm/scale", None, "id"), (p + "self_attn/q_proj/kernel", None, "T"),
                (p + "self_attn/k_proj/kernel", None, "T"), (p + "self_attn/v_proj/kernel", None, "T"),
                (p + "self_attn/gate_proj/kernel", None, "T"), (p + "self_attn/out_proj/kernel", None, "T"),
                (p + "self_attn/q_norm/scale", None, "id"), (p + "self_attn/k_norm/scale", None, "id"),
                (p + "post_attn_norm/scale", None, "id"), (p + "attn_gate", None, "id"),
                (p + "hconv_norm/scale", None, "id"), (p + "hconv/gate_conv", None, "id"),
                (p + "hconv/gate_bias", None, "id"), (p + "hconv/value_conv", None, "id"),
                (p + "hconv/out_conv", None, "id"),
            ])
        out.extend([("enc_norm/scale", None, "id"), ("registers", None, "id")])
        for l in range(cfg.attn_layers):
            out.append((f"level_norm_{l}/scale", None, "id"))
        out.extend([
            ("level_gates", None, "id"), ("dense/coarse/kernel", None, "id"),
            ("dense/fine/kernel", None, "id"), ("dense/mid/kernel", None, "id"),
            ("dense/neck_norm/scale", None, "id"), ("dense/neck_dw", None, "id"),
            ("dense/neck_pw/kernel", None, "id"),
        ])
        for idx in range(3):
            out.extend([
                (f"dense/block_norm_{idx}/scale", None, "id"),
                (f"dense/dw_{idx}", None, "id"),
                (f"dense/pw_{idx}/kernel", None, "id"),
            ])
        out.extend([
            ("dense/final_norm/scale", None, "id"), ("dense/out/kernel", None, "id"),
            ("dense/bias", None, "id"), ("dense/edge/kernel", None, "id"),
        ])
        for pre, prj in (("proto", "protos"), ("coef", "coef")):
            for idx in range(2):
                out.extend([
                    (f"dense/{pre}_norm_{idx}/scale", None, "id"),
                    (f"dense/{pre}_dw_{idx}", None, "id"),
                    (f"dense/{pre}_pw_{idx}/kernel", None, "id"),
                ])
            out.extend([
                (f"dense/{pre}_final_norm/scale", None, "id"),
                (f"dense/{prj}/kernel", None, "id"),
            ])
        out.extend([
            ("slot_proj/kernel", None, "id"), ("slot_norm/scale", None, "id"),
            ("slot_pool/kernel", None, "T"), ("reader/w0", None, "id"),
            ("reader/stage_norm_0/scale", None, "id"),
        ])
        for st in range(3):
            out.extend([
                (f"reader/dw_{st}", None, "id"),
                (f"reader/pw_{st}/kernel", None, "T"),
                (f"reader/stage_norm_{st + 1}/scale", None, "id"),
            ])
        for b in range(cfg.reader_blocks):
            out.extend([
                (f"reader/norm_{b}/scale", None, "id"),
                (f"reader/mix_{b}", None, "id"),
                (f"reader/up_{b}/kernel", None, "T"),
                (f"reader/down_{b}/kernel", None, "T"),
            ])
        out.extend([
            ("reader/final_norm/scale", None, "id"), ("reader/out/kernel", None, "T"),
            ("reader/out/bias", None, "id"), ("reader_charset", None, "id"),
            ("tokenizer", None, "id"),
        ])
        return out

    def _decode(self, dt: int, shape: tuple[int, ...], boff: int, nbytes: int, grp: int, bits: int) -> np.ndarray:
        buf = self._pread_exact(boff, nbytes)
        numel = int(math.prod(shape))
        if dt == 1:
            return np.frombuffer(buf, dtype="<f2", count=numel).astype(np.float32).reshape(shape)
        if dt == 2:
            return np.frombuffer(buf, dtype="<f4", count=numel).astype(np.float32).reshape(shape).copy()
        rows, cols = int(shape[0]), int(math.prod(shape[1:]))
        in_pad = math.ceil(cols / grp) * grp
        row_bytes = (in_pad * bits) // 8
        qbytes = rows * row_bytes
        packed = np.frombuffer(buf, dtype=np.uint8, count=qbytes).reshape(rows, row_bytes)
        scales = np.frombuffer(buf, dtype="<f2", count=rows * (in_pad // grp), offset=qbytes).astype(np.float32)
        if bits == 2:
            idx = np.stack([(packed >> s) & 3 for s in (0, 2, 4, 6)], axis=-1).reshape(rows, in_pad)
        elif bits == 4:
            idx = np.stack([packed & 0xF, (packed >> 4) & 0xF], axis=-1).reshape(rows, in_pad)
        else:
            b3 = packed.reshape(rows, -1, 3).astype(np.uint32)
            word = b3[..., 0] | (b3[..., 1] << 8) | (b3[..., 2] << 16)
            idx = np.stack([(word >> (3 * k)) & 7 for k in range(8)], axis=-1).reshape(rows, in_pad)
        vals = (self._cb[bits][idx].reshape(rows, in_pad // grp, grp) * scales.reshape(rows, in_pad // grp, 1))
        # Apply unnormalized FWHT on last axis scaled by 1/sqrt(grp)
        out = vals.astype(np.float32, copy=True)
        step = 1
        while step < grp:
            v = out.reshape(*out.shape[:-1], -1, 2, step)
            a, b = v[..., 0, :].copy(), v[..., 1, :].copy()
            v[..., 0, :], v[..., 1, :] = a + b, a - b
            step <<= 1
        return (out * np.float32(1.0 / math.sqrt(grp))).reshape(rows, in_pad)[:, :cols].reshape(shape)

    def tensor(self, name: str, layer: int | None = None) -> np.ndarray:
        dt, shape, boff, nbytes, grp, bits, _ = self._recs[(name, layer)]
        return self._decode(dt, shape, boff, nbytes, grp, bits)

    def linear(self, name: str, layer: int | None = None) -> np.ndarray:
        dt, shape, boff, nbytes, grp, bits, tr = self._recs[(name, layer)]
        arr = self._decode(dt, shape, boff, nbytes, grp, bits)
        return arr if tr == "T" else arr.T.copy()


def _silu(x: np.ndarray) -> np.ndarray:
    return (x / (1.0 + np.exp(np.clip(-x, -80.0, 80.0)))).astype(np.float32)


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    return (
        0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))
    ).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(np.clip(-x, -80.0, 80.0)))).astype(np.float32)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def _rms_unit(x: np.ndarray) -> np.ndarray:
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + RMS_EPS)).astype(np.float32)


def _zcrmsnorm(x: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (_rms_unit(x) * (1.0 + scale)).astype(np.float32)


def _hconv_glu_unfolded(x: np.ndarray, norm: np.ndarray, g_w: np.ndarray, g_b: np.ndarray,
                        v_w: np.ndarray, o_w: np.ndarray) -> np.ndarray:
    def band_apply(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        t, dim = arr.shape
        half = kernel.shape[1] // 2
        padded = np.pad(arr, ((0, 0), (half, half)))
        win = np.lib.stride_tricks.sliding_window_view(padded, kernel.shape[1], axis=1)
        return np.einsum("tdk,dk->td", win, kernel, optimize=True).astype(np.float32)

    xn = _zcrmsnorm(x, norm)
    hw = xn @ _WALSH_F32.T
    gate = _gelu_tanh(band_apply(hw, g_w) + g_b)
    val = band_apply(hw, v_w)
    out = band_apply(gate * val, o_w)
    return (out @ _WALSH_F32.T).astype(np.float32)


def _conv3_s2_hwc(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    h, w0, ci = x.shape
    co = w.shape[1]
    kw = w.reshape(3, 3, ci, co)
    pad = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    win = np.lib.stride_tricks.sliding_window_view(pad, (3, 3), axis=(0, 1))[::2, ::2]
    return np.einsum("ijckl,klco->ijo", win, kw, optimize=True).astype(np.float32)


def _dwconv3_hwc(x: np.ndarray, w: np.ndarray, *, stride: int = 1,
                 bias: np.ndarray | None = None) -> np.ndarray:
    h, w0, c = x.shape
    kw = w.reshape(3, 3, c)
    pad = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    win = np.lib.stride_tricks.sliding_window_view(pad, (3, 3), axis=(0, 1))[::stride, ::stride]
    out = np.einsum("ijckl,klc->ijc", win, kw, optimize=True).astype(np.float32)
    return out + bias if bias is not None else out


def _up2(x: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(x, 2, axis=0), 2, axis=1)


def _sinkhorn_f64(logits: np.ndarray, iterations: int = 20) -> np.ndarray:
    x = logits.astype(np.float64).copy()
    for _ in range(iterations):
        for axis in (1, 0):
            mx = np.max(x, axis=axis, keepdims=True)
            lse = mx + np.log(np.sum(np.exp(x - mx), axis=axis, keepdims=True))
            x = x - lse
    return np.exp(x).astype(np.float32)


def _letterbox(image_path: Path, canvas: int = 512) -> dict:
    rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    src_h, src_w = rgb.shape[:2]
    ratio = canvas / max(src_w, src_h)

    def fit(v: int) -> int:
        scaled = max(1, int(math.floor(v * ratio + 0.5)))
        return min(canvas, max(32, int(math.ceil(scaled / 32.0)) * 32))

    dst_w, dst_h = fit(src_w), fit(src_h)
    sx, sy = src_w / dst_w, src_h / dst_h
    if dst_w >= src_w or dst_h >= src_h:
        fy = np.clip((np.arange(dst_h) + 0.5) * sy - 0.5, 0.0, src_h - 1.0)
        fx = np.clip((np.arange(dst_w) + 0.5) * sx - 0.5, 0.0, src_w - 1.0)
        iy = np.floor(fy).astype(np.int32)
        ix = np.floor(fx).astype(np.int32)
        ty = (fy - iy)[:, None, None]
        tx = (fx - ix)[None, :, None]
        iy1 = np.minimum(iy + 1, src_h - 1)
        ix1 = np.minimum(ix + 1, src_w - 1)
        top = rgb[iy[:, None], ix[None, :]] * (1 - tx) + rgb[iy[:, None], ix1[None, :]] * tx
        bot = rgb[iy1[:, None], ix[None, :]] * (1 - tx) + rgb[iy1[:, None], ix1[None, :]] * tx
        resized = (top * (1 - ty) + bot * ty).astype(np.float32)
    else:
        resized = np.empty((dst_h, dst_w, 3), dtype=np.float32)
        for y in range(dst_h):
            ya, yb = y * sy, (y + 1) * sy
            y0, y1 = int(math.floor(ya)), min(src_h, int(math.ceil(yb)))
            wy = np.minimum(yb, np.arange(y0, y1) + 1.0) - np.maximum(ya, np.arange(y0, y1))
            for x in range(dst_w):
                xa, xb = x * sx, (x + 1) * sx
                x0, x1 = int(math.floor(xa)), min(src_w, int(math.ceil(xb)))
                wx = np.minimum(xb, np.arange(x0, x1) + 1.0) - np.maximum(xa, np.arange(x0, x1))
                ww = wy[:, None] * wx[None, :]
                resized[y, x] = (
                    (rgb[y0:y1, x0:x1] * ww[:, :, None]).sum(axis=(0, 1)) / ww.sum()
                ).astype(np.float32)

    out = np.zeros((canvas, canvas, 3), dtype=np.float32)
    out[:dst_h, :dst_w] = resized / 127.5 - 1.0
    return {
        "canvas": out,
        "orig_w": src_w,
        "orig_h": src_h,
        "lb_w": dst_w,
        "lb_h": dst_h,
        "gh": dst_h // 32,
        "gw": dst_w // 32,
        "sx": dst_w / src_w,
        "sy": dst_h / src_h,
    }


def _rope2d(x: np.ndarray, grid: int, theta: float) -> np.ndarray:
    out = x.copy()
    rows = np.arange(grid * grid, dtype=np.float32) // grid
    cols = np.arange(grid * grid, dtype=np.float32) % grid
    inv = np.power(np.float64(theta), -2.0 * np.arange(8, dtype=np.float64) / 16.0).astype(
        np.float32
    )
    ang = np.concatenate([rows[:, None] * inv[None, :], cols[:, None] * inv[None, :]], axis=-1)
    c = np.cos(ang)[:, None, :].astype(np.float32)
    s = np.sin(ang)[:, None, :].astype(np.float32)
    u = out[: grid * grid, :, :16].copy()
    v = out[: grid * grid, :, 16:].copy()
    out[: grid * grid, :, :16] = u * c - v * s
    out[: grid * grid, :, 16:] = v * c + u * s
    return out


def _rope1d(x: np.ndarray, pos: int, theta: float) -> np.ndarray:
    d = x.shape[-1]
    half = d // 2
    inv = np.power(np.float64(theta), -2.0 * np.arange(half, dtype=np.float64) / d).astype(
        np.float32
    )
    ang = np.float32(pos) * inv
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    u, v = x[..., :half], x[..., half:]
    return np.concatenate([u * c - v * s, v * c + u * s], axis=-1).astype(np.float32)


class MirageReference:
    """Faithful NumPy FP32 oracle for ``Cactus-Compute/mirage``."""

    def __init__(self, checkpoint_dir: Path) -> None:
        self.cfg = config_module.resolve(checkpoint_dir)
        self.archive = _IndependentCactReader(checkpoint_dir / "mirage.cact", self.cfg)
        self._t_cache: dict[tuple[str, int | None], np.ndarray] = {}
        self._l_cache: dict[tuple[str, int | None], np.ndarray] = {}
        self.tokenizer = self.archive.tokenizer
        self.embed = self._t("embedding/embedding")
        self.ref_base = self.tokenizer.size
        self.lang_tag_start = self.tokenizer.piece_id("<|en|>")
        self.perm1 = self._t("hada_perm1").astype(np.int64)
        self.perm2 = self._t("hada_perm2").astype(np.int64)

    def _t(self, name: str, layer: int | None = None) -> np.ndarray:
        key = (name, layer)
        if key not in self._t_cache:
            self._t_cache[key] = self.archive.tensor(name, layer)
        return self._t_cache[key]

    def _l(self, name: str, layer: int | None = None) -> np.ndarray:
        key = (name, layer)
        if key not in self._l_cache:
            self._l_cache[key] = self.archive.linear(name, layer)
        return self._l_cache[key]

    def _encode(self, lb: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.cfg
        gh, gw = lb["gh"], lb["gw"]

        def mask_hwc(arr: np.ndarray, stride: int) -> np.ndarray:
            mult = 32 // stride
            m = np.zeros(arr.shape[:2], dtype=np.float32)
            m[: gh * mult, : gw * mult] = 1.0
            return arr * m[:, :, None]

        x = _zcrmsnorm(_conv3_s2_hwc(lb["canvas"], self._t("stem/w0")), self._t("stem/norm_0/scale"))
        x = mask_hwc(x, 2)
        skips = {}
        for j in range(4):
            h = _dwconv3_hwc(_silu(x), self._t(f"stem/dw_{j + 1}"), stride=2)
            h = h @ self._l(f"stem/pw_{j + 1}/kernel").T
            x = mask_hwc(_zcrmsnorm(h, self._t(f"stem/norm_{j + 1}/scale")), 2 << (j + 1))
            if (2 << (j + 1)) in (8, 16):
                skips[2 << (j + 1)] = _silu(x)
        x = _silu(x)

        m16 = np.zeros((16, 16, 1), dtype=np.float32)
        m16[:gh, :gw, 0] = 1.0

        for layer in range(cfg.body_layers):
            p = f"body_{layer}/"
            zn = _zcrmsnorm(x, self._t(p + "mix_norm/scale"))
            v = _dwconv3_hwc(zn, self._t(p + "mix/dw_value"), bias=self._t(p + "mix/b_value"))
            gt = _dwconv3_hwc(zn, self._t(p + "mix/dw_gate"), bias=self._t(p + "mix/b_gate"))
            vg = v * _silu(gt) * m16
            x = x + _dwconv3_hwc(vg, self._t(p + "mix/dw_down")) * m16

            hm = _hconv_glu_unfolded(
                x.reshape(256, 512),
                self._t(p + "hconv_norm/scale"),
                self._t(p + "hconv/gate_conv"),
                self._t(p + "hconv/gate_bias"),
                self._t(p + "hconv/value_conv"),
                self._t(p + "hconv/out_conv"),
            ).reshape(16, 16, 512) * m16
            r = np.sqrt(np.sum(hm * hm, axis=(0, 1)) + RMS_EPS)
            nx = r / (np.mean(r) + RMS_EPS)
            upd = hm + self._t(p + "grn/gamma") * hm * nx + self._t(p + "grn/beta")
            x = x + upd * m16

        z = np.concatenate([x.reshape(256, 512), self._t("registers")], axis=0)
        valids = np.concatenate([m16.reshape(256) > 0, np.ones(4, dtype=bool)])
        valids_f = valids.astype(np.float32)[:, None]
        level_gates = self._t("level_gates")
        enc_mem = np.zeros((256, 512), dtype=np.float32)

        enc_q_heads = cfg.attn_heads
        enc_kv_heads = cfg.attn_kv_heads
        enc_qk_dim = cfg.attn_qk_dim
        enc_v_dim = cfg.attn_v_dim
        enc_gqa = enc_q_heads // enc_kv_heads
        enc_qk_scale = float(enc_qk_dim) ** -0.5
        enc_ctx_dim = enc_q_heads * enc_v_dim

        for layer in range(cfg.attn_layers):
            p = f"top_{layer}/"
            enc_mem += _zcrmsnorm(z[:256], self._t(f"level_norm_{layer}/scale")) * level_gates[layer]
            zn = _zcrmsnorm(z, self._t(p + "attn_norm/scale"))
            q = _rope2d(
                _zcrmsnorm(
                    (zn @ self._l(p + "self_attn/q_proj/kernel").T).reshape(260, enc_q_heads, enc_qk_dim),
                    self._t(p + "self_attn/q_norm/scale"),
                ),
                16,
                cfg.enc_rope_theta,
            )
            k = _rope2d(
                _zcrmsnorm(
                    (zn @ self._l(p + "self_attn/k_proj/kernel").T).reshape(260, enc_kv_heads, enc_qk_dim),
                    self._t(p + "self_attn/k_norm/scale"),
                ),
                16,
                cfg.enc_rope_theta,
            )
            v = (zn @ self._l(p + "self_attn/v_proj/kernel").T).reshape(260, enc_kv_heads, enc_v_dim)
            k_rep = np.repeat(k, enc_gqa, axis=1)
            v_rep = np.repeat(v, enc_gqa, axis=1)
            sc = np.einsum("ihd,jhd->hij", q, k_rep) * enc_qk_scale
            sc = np.where(valids[None, None, :], sc, -np.inf)
            w = _softmax(sc, axis=-1)
            ctx = np.einsum("hij,jhd->ihd", w, v_rep).reshape(260, enc_ctx_dim)
            ctx *= _sigmoid(zn @ self._l(p + "self_attn/gate_proj/kernel").T)
            ao = _zcrmsnorm(
                ctx @ self._l(p + "self_attn/out_proj/kernel").T,
                self._t(p + "post_attn_norm/scale"),
            )
            ag = float(_sigmoid(self._t(p + "attn_gate").reshape(-1)[0]))
            z = z + valids_f * (ag * ao)
            hm = _hconv_glu_unfolded(
                z,
                self._t(p + "hconv_norm/scale"),
                self._t(p + "hconv/gate_conv"),
                self._t(p + "hconv/gate_bias"),
                self._t(p + "hconv/value_conv"),
                self._t(p + "hconv/out_conv"),
            )
            z = z + valids_f * hm

        enc_mem = (enc_mem + _zcrmsnorm(z[:256], self._t("enc_norm/scale"))).reshape(16, 16, 512) * m16

        t32 = _up2(enc_mem @ self._l("dense/coarse/kernel").T) + skips[16] @ self._l("dense/mid/kernel").T
        t32 = t32 + _dwconv3_hwc(_silu(_zcrmsnorm(t32, self._t("dense/neck_norm/scale"))), self._t("dense/neck_dw")) @ self._l("dense/neck_pw/kernel").T
        f64 = _up2(t32) + skips[8] @ self._l("dense/fine/kernel").T
        for idx in range(3):
            f64 = f64 + _dwconv3_hwc(
                _silu(_zcrmsnorm(f64, self._t(f"dense/block_norm_{idx}/scale"))),
                self._t(f"dense/dw_{idx}"),
            ) @ self._l(f"dense/pw_{idx}/kernel").T
        dm = mask_hwc(_silu(_zcrmsnorm(f64, self._t("dense/final_norm/scale"))), 8)
        det = dm @ self._l("dense/out/kernel").T + self._t("dense/bias")
        return enc_mem.reshape(256, 512), dm, det

    def _proposals(self, det: np.ndarray, lb: dict, kind: int, conf: float, max_n: int) -> list[dict]:
        vh8, vw8 = (lb["lb_h"] + 7) // 8, (lb["lb_w"] + 7) // 8
        if not np.all(np.isfinite(det)):
            raise ValueError("mirage reference det_map contains non-finite values")
        peaks = []
        for i in range(vh8):
            for j in range(vw8):
                v = float(det[i, j, kind])
                sc = float(_sigmoid(np.float32(v)))
                if sc < conf:
                    continue
                is_max = True
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if di == 0 and dj == 0:
                            continue
                        a, b = i + di, j + dj
                        if 0 <= a < vh8 and 0 <= b < vw8 and det[a, b, kind] > v:
                            is_max = False
                            break
                    if not is_max:
                        break
                if is_max:
                    peaks.append((float(v), sc, i, j))
        peaks.sort(key=lambda p: -p[0])
        cw, ch = lb["lb_w"] / 512.0, lb["lb_h"] / 512.0
        out = []
        for _, sc, i, j in peaks:
            if len(out) >= max_n:
                break
            row = det[i, j]
            w, h = abs(float(row[2 + kind * 2])), abs(float(row[3 + kind * 2]))
            xc, yc = j + float(row[6 + kind * 2]), i + float(row[7 + kind * 2])
            x0 = max(0.0, (xc - w * 0.5) / 64.0)
            y0 = max(0.0, (yc - h * 0.5) / 64.0)
            x1 = min(cw, (xc + w * 0.5) / 64.0)
            y1 = min(ch, (yc + h * 0.5) / 64.0)
            if x1 <= x0 or y1 <= y0:
                continue
            px0, py0 = x0 * 512.0 / lb["sx"], y0 * 512.0 / lb["sy"]
            px1 = min(lb["orig_w"], x1 * 512.0 / lb["sx"])
            py1 = min(lb["orig_h"], y1 * 512.0 / lb["sy"])
            # Round half away from zero to match C std::llround / published libcactus.so.
            bbox = [
                int(math.floor(px0 / lb["orig_w"] * 1000.0 + 0.5)),
                int(math.floor(py0 / lb["orig_h"] * 1000.0 + 0.5)),
                int(math.floor(px1 / lb["orig_w"] * 1000.0 + 0.5)),
                int(math.floor(py1 / lb["orig_h"] * 1000.0 + 0.5)),
            ]
            b = [float(np.float32(v)) for v in (x0, y0, x1, y1)]
            out.append({"score": sc, "row": i, "col": j, "norm_box": b, "bbox": bbox})
        out.sort(key=lambda p: (p["row"], p["col"]))
        return out

    def generate(
        self,
        image_path: Path,
        *,
        language: str = "en",
        max_new_tokens: int | None = None,
        capacity: int | None = None,
    ) -> tuple[list[int], str, dict[int, list[int]]]:
        cfg = self.cfg
        effective_cap = cfg.max_seq_len if capacity is None else capacity
        if (
            isinstance(effective_cap, bool)
            or not isinstance(effective_cap, int)
            or not 1 <= effective_cap <= cfg.max_seq_len
        ):
            raise ValueError(f"mirage capacity must be in [1, {cfg.max_seq_len}]")
        prefix = [self.tokenizer.piece_id(f"<|{language}|>")] + self.tokenizer.encode(
            f"<think>lang: {language}"
        )
        remaining = effective_cap - len(prefix)
        if remaining < 1:
            raise ValueError("mirage has no decode capacity left after its prefix")
        if max_new_tokens is not None and (
            isinstance(max_new_tokens, bool)
            or not isinstance(max_new_tokens, int)
            or not 1 <= max_new_tokens <= remaining
        ):
            raise ValueError(
                f"mirage max_new_tokens must be in [1, {remaining}] for this prompt"
            )
        limit = remaining if max_new_tokens is None else max_new_tokens

        lb = _letterbox(image_path, cfg.canvas)
        enc_mem, dm, det = self._encode(lb)
        if not (np.all(np.isfinite(enc_mem)) and np.all(np.isfinite(dm)) and np.all(np.isfinite(det))):
            raise ValueError("mirage reference encoder produced non-finite outputs")
        objs = self._proposals(det, lb, 0, 0.3, cfg.max_objects)
        txts = self._proposals(det, lb, 1, 0.3, cfg.max_text_lines)

        ref_bboxes: dict[int, list[int]] = {}
        slots = []
        allowed = np.ones(self.embed.shape[0], dtype=bool)
        allowed[self.lang_tag_start :] = False
        for bad in (self.tokenizer.pad_id, self.tokenizer.bos_id, self.tokenizer.unk_id):
            allowed[bad] = False

        slot_proj = self._l("slot_proj/kernel")
        slot_pool = self._l("slot_pool/kernel")
        slot_norm = self._t("slot_norm/scale")
        sqrt_dim = math.sqrt(cfg.dim)

        def add_slot(prop: dict, ref_id: int) -> None:
            allowed[ref_id] = True
            ref_bboxes[ref_id] = prop["bbox"]
            feat = np.zeros(192, dtype=np.float32)
            feat[:128] = dm[prop["row"], prop["col"]]
            for c in range(4):
                for r in range(8):
                    ang = (1 << r) * math.pi * prop["norm_box"][c]
                    feat[128 + c * 16 + r] = math.sin(ang)
                    feat[128 + c * 16 + 8 + r] = math.cos(ang)
            cells = set()
            for ii in range(lb["gh"]):
                cy = (ii + 0.5) / 16.0
                if prop["norm_box"][1] <= cy <= prop["norm_box"][3]:
                    for jj in range(lb["gw"]):
                        cx = (jj + 0.5) / 16.0
                        if prop["norm_box"][0] <= cx <= prop["norm_box"][2]:
                            cells.add(ii * 16 + jj)
            cells.add(min(lb["gh"] - 1, prop["row"] >> 2) * 16 + min(lb["gw"] - 1, prop["col"] >> 2))
            pooled = np.mean([enc_mem[c] for c in sorted(cells)], axis=0).astype(np.float32)
            z = feat @ slot_proj.T + pooled @ slot_pool.T
            slots.append(_zcrmsnorm(z, slot_norm) + self.embed[ref_id] * sqrt_dim)

        for idx, p in enumerate(objs):
            add_slot(p, self.ref_base + idx)
        for idx, p in enumerate(txts):
            add_slot(p, self.ref_base + cfg.max_objects + idx)

        spatial_valid = [ii * 16 + jj for ii in range(lb["gh"]) for jj in range(lb["gw"])]
        mem = np.concatenate([enc_mem[spatial_valid]] + ([np.stack(slots)] if slots else []), axis=0)
        q_heads = cfg.dec_q_heads
        kv_heads = cfg.dec_kv_heads
        qk_dim = cfg.dec_qk_dim
        v_dim = cfg.dec_v_dim
        gqa = q_heads // kv_heads
        q_width = q_heads * qk_dim
        k_width = kv_heads * qk_dim
        v_width = kv_heads * v_dim
        mhc_width = 4 * cfg.dim
        qk_scale = float(qk_dim) ** -0.5

        ck_all, cv_all = [], []
        for l in range(cfg.dec_layers):
            ck = _zcrmsnorm(
                (mem @ self._l("dec/cross_attn/k_proj/kernel", l).T).reshape(len(mem), q_heads, qk_dim),
                self._t("dec/cross_attn/k_norm/scale", l),
            )
            cv = (mem @ self._l("dec/cross_attn/v_proj/kernel", l).T).reshape(len(mem), q_heads, v_dim)
            ck_all.append(ck)
            cv_all.append(cv)

        mhc_a_pre = self._t("stack/mhc_a_pre")
        mhc_a_post = self._t("stack/mhc_a_post")
        mhc_a_res = self._t("stack/mhc_a_res")
        mhc_b_pre = self._t("stack/mhc_b_pre").reshape(cfg.dec_layers, 4)
        mhc_b_post = self._t("stack/mhc_b_post").reshape(cfg.dec_layers, 4)
        mhc_b_res = self._t("stack/mhc_b_res").reshape(cfg.dec_layers, 4, 4)
        mhc_phi_pre = self._t("stack/mhc_phi_pre").reshape(cfg.dec_layers, 4, mhc_width)
        mhc_phi_post = self._t("stack/mhc_phi_post").reshape(cfg.dec_layers, 4, mhc_width)
        mhc_phi_res = self._t("stack/mhc_phi_res").reshape(cfg.dec_layers, 16, mhc_width)

        k_cache = [[] for _ in range(cfg.dec_layers)]
        v_cache = [[] for _ in range(cfg.dec_layers)]
        q_hist = [np.zeros((2, q_width), dtype=np.float32) for _ in range(cfg.dec_layers)]
        k_hist = [np.zeros((2, k_width), dtype=np.float32) for _ in range(cfg.dec_layers)]
        v_hist = [np.zeros((2, v_width), dtype=np.float32) for _ in range(cfg.dec_layers)]
        ev_hist = [np.zeros((9, cfg.dim), dtype=np.float32) for _ in range(len(cfg.engram_sites))]
        history: list[int] = []

        def step(tok: int, pos: int) -> np.ndarray:
            history.append(tok)
            x_lanes = np.tile((self.embed[tok] * sqrt_dim)[None, :], (4, 1))
            for l in range(cfg.dec_layers):
                lane = l % 4
                xh = _rms_unit(x_lanes.reshape(mhc_width))
                bp = np.array([4.0 if n == lane else -4.0 for n in range(4)], dtype=np.float32)
                bq = np.array([0.0 if n == lane else -4.0 for n in range(4)], dtype=np.float32)
                h_pre = _sigmoid(mhc_a_pre[l] * (xh @ mhc_phi_pre[l].T) + mhc_b_pre[l] + bp)
                h_post = 2.0 * _sigmoid(mhc_a_post[l] * (xh @ mhc_phi_post[l].T) + mhc_b_post[l] + bq)
                u = (h_pre[:, None] * x_lanes).sum(axis=0)
                r_mat = _sinkhorn_f64(mhc_a_res[l] * (xh @ mhc_phi_res[l].T).reshape(4, 4) + mhc_b_res[l])
                x = u.copy()

                if l in cfg.engram_sites:
                    si = cfg.engram_sites.index(l)
                    etab = self._t(f"engrams_{si}/embedding").reshape(4, cfg.engram_slots, 128)
                    parts = []
                    tab_idx = 0
                    for oi, order in enumerate(cfg.engram_orders):
                        for h in range(cfg.engram_hashes):
                            if pos < order - 1:
                                parts.append(np.zeros(128, dtype=np.float32))
                            else:
                                acc = (ENGRAM_SEED * (oi * cfg.engram_hashes + h + 1)) & 0xFFFFFFFF
                                for j in range(order):
                                    tid = history[pos - j] & 0xFFFFFFFF
                                    acc = ((acc ^ tid) * ENGRAM_PRIME) & 0xFFFFFFFF
                                acc ^= (acc >> 15)
                                parts.append(etab[tab_idx, acc % cfg.engram_slots])
                            tab_idx += 1
                    vec = np.concatenate(parts)
                    ek = vec @ self._l(f"engrams_{si}/key_proj/kernel").T
                    ev = vec @ self._l(f"engrams_{si}/value_proj/kernel").T
                    taps = self._t(f"engrams_{si}/taps").reshape(ENGRAM_TAPS, 512)
                    ev_out = taps[0] * ev
                    for ti in range(1, ENGRAM_TAPS):
                        ev_out = ev_out + taps[ti] * ev_hist[si][ti * ENGRAM_DILATION - 1]
                    ev_hist[si] = np.concatenate([ev[None, :], ev_hist[si][:-1]], axis=0)
                    alpha = float(_sigmoid(np.dot(_rms_unit(x), _rms_unit(ek)) / sqrt_dim))
                    x = x + alpha * ev_out

                xn = _zcrmsnorm(x, self._t("dec/ZCRMSNorm_0/scale", l))
                q0 = xn @ self._l("dec/self_attn/q_proj/kernel", l).T
                k0 = xn @ self._l("dec/self_attn/k_proj/kernel", l).T
                v0 = xn @ self._l("dec/self_attn/v_proj/kernel", l).T
                qt = self._t("dec/self_attn/q_taps", l).reshape(3, q_width)
                kt = self._t("dec/self_attn/k_taps", l).reshape(3, k_width)
                vt = self._t("dec/self_attn/v_taps", l).reshape(3, v_width)
                q_t = qt[0] * q0 + qt[1] * q_hist[l][0] + qt[2] * q_hist[l][1]
                k_t = kt[0] * k0 + kt[1] * k_hist[l][0] + kt[2] * k_hist[l][1]
                v_t = vt[0] * v0 + vt[1] * v_hist[l][0] + vt[2] * v_hist[l][1]
                q_hist[l] = np.stack([q0, q_hist[l][0]])
                k_hist[l] = np.stack([k0, k_hist[l][0]])
                v_hist[l] = np.stack([v0, v_hist[l][0]])

                q = _rope1d(_zcrmsnorm(q_t.reshape(q_heads, qk_dim), self._t("dec/self_attn/q_norm/scale", l)), pos, cfg.dec_rope_theta)
                k = _rope1d(_zcrmsnorm(k_t.reshape(kv_heads, qk_dim), self._t("dec/self_attn/k_norm/scale", l)), pos, cfg.dec_rope_theta)
                v = v_t.reshape(kv_heads, v_dim)
                k_cache[l].append(k)
                v_cache[l].append(v)
                kc = np.stack(k_cache[l], axis=0)
                vc = np.stack(v_cache[l], axis=0)
                att = np.empty((q_heads, v_dim), dtype=np.float32)
                for h in range(q_heads):
                    sc = (kc[:, h // gqa] @ q[h]) * qk_scale
                    att[h] = _softmax(sc) @ vc[:, h // gqa]
                att = att.reshape(cfg.dim) * _sigmoid(xn @ self._l("dec/self_attn/gate_proj/kernel", l).T)
                so = _zcrmsnorm(att @ self._l("dec/self_attn/out_proj/kernel", l).T, self._t("dec/post_attn_norm/scale", l))
                ag = float(_sigmoid(self._t("dec/attn_gate", l).reshape(-1)[0]))
                x = x + ag * so

                cxn = _zcrmsnorm(x, self._t("dec/cross_norm/scale", l))
                cq = _zcrmsnorm(
                    (cxn @ self._l("dec/cross_attn/q_proj/kernel", l).T).reshape(q_heads, qk_dim),
                    self._t("dec/cross_attn/q_norm/scale", l),
                )
                catt = np.empty((q_heads, v_dim), dtype=np.float32)
                for h in range(q_heads):
                    sc = (ck_all[l][:, h] @ cq[h]) * qk_scale
                    catt[h] = _softmax(sc) @ cv_all[l][:, h]
                catt = catt.reshape(cfg.dim) * _sigmoid(cxn @ self._l("dec/cross_attn/gate_proj/kernel", l).T)
                co = _zcrmsnorm(catt @ self._l("dec/cross_attn/out_proj/kernel", l).T, self._t("dec/post_cross_norm/scale", l))
                cg = float(_sigmoid(self._t("dec/cross_gate", l).reshape(-1)[0]))
                x = x + cg * co

                hxn = _zcrmsnorm(x, self._t("dec/pre_hada_norm/scale", l))
                cond = 1.0 + _softmax(hxn @ self._t("dec/hadamard_mlp/cond_v", l)) @ self._t("dec/hadamard_mlp/cond_u", l)
                z1 = (self._t("dec/hadamard_mlp/d1", l) * hxn).reshape(16, 32)
                y1 = (self._t("dec/hadamard_mlp/w1a", l).T @ (z1 @ self._t("dec/hadamard_mlp/w1b", l))).reshape(512)[self.perm1]
                z2 = _silu(self._t("dec/hadamard_mlp/d2", l) * cond * y1 + self._t("dec/hadamard_mlp/b2", l)).reshape(16, 32)
                y2 = (self._t("dec/hadamard_mlp/w2a", l).T @ (z2 @ self._t("dec/hadamard_mlp/w2b", l))).reshape(512)[self.perm2]
                z3 = (self._t("dec/hadamard_mlp/d3", l) * y2).reshape(16, 32)
                y3 = (self._t("dec/hadamard_mlp/w3a", l).T @ (z3 @ self._t("dec/hadamard_mlp/w3b", l))).reshape(512) * self._t("dec/hadamard_mlp/d4", l)
                x = x + y3

                x_lanes = r_mat @ x_lanes + h_post[:, None] * (x - u)[None, :]

            final_h = _zcrmsnorm(x_lanes.mean(axis=0), self._t("stack/final_norm/scale"))
            step_logits = (final_h @ self.embed.T).astype(np.float32)
            if not np.all(np.isfinite(step_logits)):
                raise ValueError(f"mirage reference produced non-finite logits at pos {pos}")
            return step_logits

        logits = None
        pos = 0
        for tok in prefix:
            logits = step(tok, pos)
            pos += 1

        generated: list[int] = []
        for idx in range(limit):
            masked = np.where(allowed, logits, -np.inf)
            nxt = int(np.argmax(masked))
            generated.append(nxt)
            if nxt == self.tokenizer.eos_id or idx + 1 == limit:
                break
            logits = step(nxt, pos)
            pos += 1

        return generated, self.decode(generated, ref_bboxes), ref_bboxes

    def decode(self, token_ids: list[int], ref_bboxes: dict[int, list[int]]) -> str:
        raw = bytearray()
        for idx in token_ids:
            if idx >= self.ref_base:
                box = ref_bboxes.get(idx)
                text = f"[{box[0]},{box[1]},{box[2]},{box[3]}]" if box else f"<r{idx - self.ref_base}>"
                raw.extend(text.encode("utf-8"))
                continue
            if 0 <= idx < self.tokenizer.size:
                kind = self.tokenizer.types[idx]
                if kind in (1, 2):
                    continue
                piece = self.tokenizer.pieces[idx]
                if kind == 4:
                    raw.append(int(piece[3:5], 16))
                else:
                    raw.extend(piece.encode("utf-8"))
        out = raw.decode("utf-8", errors="replace").replace("\u2581", " ")
        if self.tokenizer.add_dummy_prefix and out.startswith(" "):
            out = out[1:]
        return out
