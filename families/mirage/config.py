# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration resolution and validation for Mirage checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SUPPORTED_LANGUAGES = ("en", "de", "fr", "es", "it", "nl", "pl")
RMS_EPS = 1e-6
ENGRAM_SUB_DIM = 128
ENGRAM_TAPS = 4
ENGRAM_DILATION = 3
ENGRAM_SEED = 0x9E3779B9
ENGRAM_PRIME = 0x01000193


@dataclass(frozen=True)
class MirageConfig:
    dim: int
    dec_layers: int
    dec_q_heads: int
    dec_kv_heads: int
    dec_qk_dim: int
    dec_v_dim: int
    dec_taps: int
    lanes: int
    engram_sites: tuple[int, ...]
    engram_orders: tuple[int, ...]
    engram_slots: int
    engram_hashes: int
    dec_rope_theta: float
    canvas: int
    stem_channels: tuple[int, ...]
    body_layers: int
    hconv_kernel: int
    mix_kernel: int
    attn_layers: int
    attn_heads: int
    attn_kv_heads: int
    attn_qk_dim: int
    attn_v_dim: int
    enc_rope_theta: float
    registers: int
    max_seq_len: int
    max_objects: int
    max_text_lines: int
    dense_dim: int
    reader_blocks: int
    pad_id: int
    eos_id: int
    bos_id: int

    @property
    def max_slots(self) -> int:
        return self.max_objects + self.max_text_lines

    @property
    def coarse_grid(self) -> int:
        return self.canvas // 32

    @property
    def coarse_cells(self) -> int:
        return self.coarse_grid * self.coarse_grid

    @property
    def max_memory_length(self) -> int:
        return self.coarse_cells + self.max_slots


def _require_int(data: dict[str, Any], key: str, *, minimum: int = 1) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"mirage config architecture.{key} must be an integer >= {minimum}")
    return value


def _require_int_tuple(data: dict[str, Any], key: str, *, minimum: int = 1) -> tuple[int, ...]:
    raw = data.get(key)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"mirage config architecture.{key} must be a non-empty list of integers")
    out = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int) or item < minimum:
            raise ValueError(f"mirage config architecture.{key} entries must be integers >= {minimum}")
        out.append(item)
    return tuple(out)


def _require_float(data: dict[str, Any], key: str) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"mirage config architecture.{key} must be a finite positive number")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"mirage config architecture.{key} must be a finite positive number")
    return out


def rope_inv_freq(theta: float, half_dim: int, max_pos: int, label: str) -> np.ndarray:
    """Compute and validate FP32 inverse RoPE frequencies using one shared FP64-to-FP32 path."""
    if half_dim <= 0:
        raise ValueError(f"mirage {label} RoPE half_dim must be positive")
    exponents = np.arange(half_dim, dtype=np.float64) / float(half_dim)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        inv_freq_f64 = 1.0 / np.power(float(theta), exponents)
        inv_freq = inv_freq_f64.astype(np.float32)
        max_angles = inv_freq * np.float32(max_pos)
    if not (
        np.all(np.isfinite(inv_freq_f64))
        and np.all(np.isfinite(inv_freq))
        and np.all(np.isfinite(max_angles))
    ):
        raise ValueError(f"mirage {label} RoPE theta={theta} overflows FP32 angles")
    return inv_freq


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"mirage config.json contains duplicate key {key!r}")
        out[key] = value
    return out


def resolve(model_dir: Path) -> MirageConfig:
    """Read and validate ``config.json`` for one Mirage checkpoint."""
    path = Path(model_dir) / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"mirage config.json is missing: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(raw, dict) or raw.get("model_type") != "mirage":
        raise ValueError("mirage config.json must declare model_type='mirage'")
    arch = raw.get("architecture")
    if not isinstance(arch, dict):
        raise ValueError("mirage config.json is missing its architecture object")

    dim = _require_int(arch, "dim")
    dec_v_dim = _require_int(arch, "v_dim")
    if dim % dec_v_dim != 0:
        raise ValueError("mirage architecture.dim must be divisible by architecture.v_dim")
    dec_q_heads = dim // dec_v_dim
    dec_kv_heads = _require_int(arch, "kv_heads")
    if dec_q_heads % dec_kv_heads != 0:
        raise ValueError("mirage decoder q heads must be divisible by kv_heads")

    cfg = MirageConfig(
        dim=dim,
        dec_layers=_require_int(arch, "dec_layers"),
        dec_q_heads=dec_q_heads,
        dec_kv_heads=dec_kv_heads,
        dec_qk_dim=_require_int(arch, "qk_dim"),
        dec_v_dim=dec_v_dim,
        dec_taps=_require_int(arch, "taps"),
        lanes=_require_int(arch, "lanes"),
        engram_sites=_require_int_tuple(arch, "sites", minimum=0),
        engram_orders=_require_int_tuple(arch, "orders", minimum=2),
        engram_slots=_require_int(arch, "slots"),
        engram_hashes=_require_int(arch, "hashes"),
        dec_rope_theta=_require_float(arch, "rope"),
        canvas=_require_int(arch, "canvas"),
        stem_channels=_require_int_tuple(arch, "stem"),
        body_layers=_require_int(arch, "body_layers"),
        hconv_kernel=_require_int(arch, "hconv_kernel"),
        mix_kernel=_require_int(arch, "mix_kernel"),
        attn_layers=_require_int(arch, "attn_layers"),
        attn_heads=_require_int(arch, "attn_heads"),
        attn_kv_heads=_require_int(arch, "attn_kv_heads"),
        attn_qk_dim=_require_int(arch, "attn_qk_dim"),
        attn_v_dim=_require_int(arch, "attn_v_dim"),
        enc_rope_theta=_require_float(arch, "enc_rope"),
        registers=_require_int(arch, "registers"),
        max_seq_len=_require_int(arch, "max_tokens"),
        max_objects=_require_int(arch, "detections"),
        max_text_lines=_require_int(arch, "regions"),
        dense_dim=_require_int(arch, "dense_dim"),
        reader_blocks=_require_int(arch, "reader_blocks"),
        pad_id=_require_int(arch, "pad", minimum=0),
        eos_id=_require_int(arch, "eos", minimum=0),
        bos_id=_require_int(arch, "bos", minimum=0),
    )

    if cfg.dim != 512 or cfg.canvas != 512:
        raise ValueError("mirage builder expects dim=512 and canvas=512")
    if cfg.dec_layers > 256 or cfg.body_layers > 256 or cfg.attn_layers > 256:
        raise ValueError("mirage layer counts exceed supported limit (256)")
    if cfg.reader_blocks > 64:
        raise ValueError("mirage reader_blocks exceeds supported limit (64)")
    if cfg.max_seq_len < 2 or cfg.max_seq_len > 65536:
        raise ValueError("mirage max_tokens must be in [2, 65536]")
    if cfg.stem_channels != (32, 64, 128, 256, 512):
        raise ValueError(f"unsupported mirage stem channels: {cfg.stem_channels}")
    if cfg.hconv_kernel != 65 or cfg.mix_kernel != 3:
        raise ValueError("mirage builder expects hconv_kernel=65 and mix_kernel=3")
    if cfg.dec_taps != 3 or cfg.lanes != 4:
        raise ValueError("mirage builder expects taps=3 and lanes=4")
    if cfg.dec_qk_dim % 2 != 0 or cfg.dec_qk_dim > 512 or cfg.dec_v_dim > 512:
        raise ValueError("mirage builder expects an even decoder qk_dim <= 512 and v_dim <= 512")
    if cfg.attn_kv_heads != 1 or cfg.attn_heads % cfg.attn_kv_heads != 0 or cfg.attn_qk_dim != 32:
        raise ValueError("unsupported mirage encoder attention head layout")
    if cfg.registers != 4:
        raise ValueError("mirage builder expects exactly 4 encoder registers")
    if cfg.engram_slots != 18432:
        raise ValueError("mirage builder expects engram slots=18432")
    if cfg.engram_hashes > 64 or any(o > 16 for o in cfg.engram_orders):
        raise ValueError("mirage engram hashes/orders exceed supported runtime limits")
    if len(cfg.engram_orders) * cfg.engram_hashes * ENGRAM_SUB_DIM != cfg.dim:
        raise ValueError("mirage engram table width must match dim")
    if any(site >= cfg.dec_layers for site in cfg.engram_sites):
        raise ValueError("mirage engram site exceeds dec_layers")
    if any(a >= b for a, b in zip(cfg.engram_sites, cfg.engram_sites[1:])):
        raise ValueError("mirage engram sites must be strictly increasing and unique")
    if cfg.dense_dim != 128:
        raise ValueError("mirage builder expects dense_dim=128")
    if not (cfg.canvas % 32 == 0 and cfg.max_objects == 64 and cfg.max_text_lines == 32):
        raise ValueError("mirage builder expects canvas divisible by 32 with 64 object and 32 text slots")
    rope_inv_freq(cfg.dec_rope_theta, cfg.dec_qk_dim // 2, cfg.max_seq_len - 1, "decoder")
    rope_inv_freq(cfg.enc_rope_theta, cfg.attn_qk_dim // 4, cfg.coarse_grid - 1, "encoder")
    return cfg
