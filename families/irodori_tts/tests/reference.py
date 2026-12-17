# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent PyTorch reference for Aratako/Irodori-TTS-v5-Small + DACVAE.

This module intentionally does not import any code from ``families/irodori_tts``.
It loads ``model.safetensors``, ``tokenizer/tokenizer.json``, and the pinned
DACVAE ``weights.pth`` directly using standard PyTorch, ``safetensors``,
``tokenizers``, and ``transformers.ModernBertModel``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickletools
import re
import struct
import tempfile
import unicodedata
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import ModernBertConfig, ModernBertModel

_SIMPLE_REPLACE = {
    "\t": " ",
    r"\[n\]": "",
    "[n]": "",
    "　": " ",
    "？": "?",
    "！": "!",
    "♥": "♡",
    "●": "○",
    "◯": "○",
    "〇": "○",
}
_REGEX_REPLACE = (
    (re.compile(r"[▼♀♂《》≪≫①②③④⑤⑥]"), ""),
    (re.compile(r"[\u02d7\u2010-\u2012\u2043\u2212]"), "-"),
    (re.compile(r"[\u2015\u2e3a\u2e3b]"), "—"),
    (re.compile(r"[\u23af\u23e4\u2500\u2501]"), ""),
    (re.compile(r"[\uff5e\u301C]"), "ー"),
    (re.compile(r"…{3,}"), "……"),
)
_TAG_RE = re.compile(r"\[[^\[\]]*\]|<[^<>]*>")
_BRACKET_OPEN = 1
_BRACKET_CLOSE_FIRST = 2
_BRACKET_INSIDE_AFTER = 4
_BRACKET_SELF_CLOSED = 8


def _strip_outer_brackets(text: str) -> str:
    pairs = {"「": "」", "『": "』", "（": "）", "【": "】", "(": ")"}
    while len(text) >= 2:
        start, end = text[0], text[-1]
        if pairs.get(start) != end:
            break
        depth = 0
        enclosing = True
        for i, ch in enumerate(text):
            if ch == start:
                depth += 1
            elif ch == end:
                depth -= 1
            if depth == 0 and i < len(text) - 1:
                enclosing = False
                break
        if enclosing and depth == 0:
            text = text[1:-1]
            continue
        break
    return text


def _normalize_text(text: str, *, preserve_tags: bool = True) -> str:
    tags: list[str] = []
    marker = "\ue000"
    if preserve_tags:
        while marker in text:
            marker = chr(ord(marker) + 1)

        def _protect(match: re.Match) -> str:
            tags.append(match.group())
            return f"{marker}{len(tags) - 1}{marker}"

        text = _TAG_RE.sub(_protect, text)

    for old, new in _SIMPLE_REPLACE.items():
        text = text.replace(old, new)
    for pat, repl in _REGEX_REPLACE:
        text = pat.sub(repl, text)
    text = _strip_outer_brackets(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("...", "…").replace("..", "…")
    for idx, tag in enumerate(tags):
        text = text.replace(f"{marker}{idx}{marker}", tag)
    return text


def _tag_dropout(text: str) -> str | None:
    stripped = _TAG_RE.sub("", text)
    return stripped if stripped != text and stripped.strip() else None


def _splitmix64_noise(seed: int, shape: tuple[int, ...]) -> np.ndarray:
    """Deterministic Box-Muller standard normal tensor matching C++ runtime SplitMix64.

    Uses Sebastiano Vigna's SplitMix64 step (public domain / CC0; see families/irodori_tts/NOTICE).
    """
    mask = (1 << 64) - 1
    state = seed & mask
    count = int(math.prod(shape))
    out = np.empty(count, dtype=np.float32)

    def _u01() -> float:
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z = (z ^ (z >> 31)) & mask
        return ((z >> 11) + 0.5) / 9007199254740992.0

    i = 0
    while i < count:
        u1 = _u01()
        u2 = _u01()
        r = math.sqrt(-2.0 * math.log(u1))
        theta = 2.0 * math.pi * u2
        out[i] = np.float32(r * math.cos(theta))
        i += 1
        if i < count:
            out[i] = np.float32(r * math.sin(theta))
            i += 1
    return out.reshape(shape)


_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024


def _read_safetensors_meta(path: Path) -> dict[str, str]:
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Safetensors checkpoint {path} is truncated")
    with path.open("rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        if hlen == 0 or hlen > _MAX_SAFETENSORS_HEADER_BYTES or 8 + hlen > file_size:
            raise ValueError(f"Invalid safetensors header length {hlen} in {path}")
        header = json.loads(f.read(hlen).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header in {path} must be a JSON object")
    meta = header.get("__metadata__", {})
    return meta if isinstance(meta, dict) else {}


def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    y = x.float() * torch.rsqrt((x.float() * x.float()).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def _half_rotary(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    # x: (B, T, H, D), positions: (B, T)
    a, b = x.chunk(2, dim=-2)
    dim = a.shape[-1]
    inv = 10000.0 ** (-torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim)
    angle = positions.float()[:, :, None] * inv
    cos, sin = angle.cos()[:, :, None], angle.sin()[:, :, None]
    even, odd = a.float()[..., 0::2], a.float()[..., 1::2]
    rot = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
    return torch.cat((rot.to(x.dtype), b), dim=-2)


def _run_condition_projector(
    sd: dict[str, torch.Tensor],
    proj_prefix: str,
    norm_prefix: str,
    state: torch.Tensor,
    mask: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    proj = F.linear(
        state, sd[f"{proj_prefix}.projector.weight"], sd[f"{proj_prefix}.projector.bias"]
    )
    res = _rms_norm(state, sd[f"{proj_prefix}.residual_norm.weight"], eps)
    res = F.silu(
        F.linear(
            res, sd[f"{proj_prefix}.residual_up.weight"], sd[f"{proj_prefix}.residual_up.bias"]
        )
    )
    res = F.linear(
        res, sd[f"{proj_prefix}.residual_down.weight"], sd[f"{proj_prefix}.residual_down.bias"]
    )
    out = (proj + res) * mask[:, :, None].to(state.dtype)
    return _rms_norm(out, sd[f"{norm_prefix}.weight"], eps)


def _predict_duration_frames(
    sd: dict[str, torch.Tensor],
    cfg: dict,
    text_states: torch.Tensor,
    text_ids: list[int],
    voice_vec: torch.Tensor,
    style_vec: torch.Tensor,
) -> float:
    dp = "duration_predictor"
    eps = float(cfg.get("norm_eps", 1e-5))
    speaker_vec = sd[f"{dp}.null_speaker"][None, :]
    h = F.linear(
        text_states, sd[f"{dp}.token_input_proj.weight"], sd[f"{dp}.token_input_proj.bias"]
    )
    for idx in range(int(cfg.get("duration_layers", 3))):
        bp = f"{dp}.token_blocks.{idx}"
        hn = _rms_norm(h, sd[f"{bp}.norm.weight"], eps)
        mod = (
            F.linear(
                F.silu(speaker_vec), sd[f"{bp}.modulation.weight"], sd[f"{bp}.modulation.bias"]
            )
            + F.linear(F.silu(voice_vec), sd[f"{bp}.voice_modulation.weight"])
            + F.linear(F.silu(style_vec), sd[f"{bp}.style_modulation.weight"])
        )
        shift, scale, gate = (part.unsqueeze(1) for part in mod.chunk(3, dim=-1))
        hn = hn * (1.0 + scale) + shift
        mlp = F.linear(
            F.silu(F.linear(hn, sd[f"{bp}.mlp.w1.weight"]))
            * F.linear(hn, sd[f"{bp}.mlp.w3.weight"]),
            sd[f"{bp}.mlp.w2.weight"],
        )
        h = h + torch.tanh(gate) * mlp

    h_flat = h[0]  # (S, H)
    tok_logits = F.linear(
        _rms_norm(h_flat, sd[f"{dp}.token_out_norm.weight"], eps),
        sd[f"{dp}.token_out_proj.weight"],
        sd[f"{dp}.token_out_proj.bias"],
    ).squeeze(-1)
    scope_alpha = F.linear(
        _rms_norm(h_flat, sd[f"{dp}.scope_rate_norm.weight"], eps),
        sd[f"{dp}.scope_rate_out_proj.weight"],
        sd[f"{dp}.scope_rate_out_proj.bias"],
    ).squeeze(-1)

    seq_len = len(text_ids)
    bracket_codes = sd[f"{dp}.bracket_codes"].cpu().numpy()
    codes = [int(bracket_codes[min(max(t, 0), len(bracket_codes) - 1)]) & 0xFF for t in text_ids]
    has_b = [c != 0 for c in codes]
    opens = [(c & _BRACKET_OPEN) != 0 for c in codes]
    close_first = [(c & _BRACKET_CLOSE_FIRST) != 0 for c in codes]
    inside_after = [(c & _BRACKET_INSIDE_AFTER) != 0 for c in codes]
    self_closed = [(c & _BRACKET_SELF_CLOSED) != 0 for c in codes]

    state_after = [False] * seq_len
    last_b = -1
    for i in range(seq_len):
        if has_b[i]:
            last_b = i
        state_after[i] = last_b >= 0 and inside_after[last_b]
    inside_before = [False] + state_after[:-1]

    first_at_or_after = [seq_len] * seq_len
    nxt = seq_len
    for i in range(seq_len - 1, -1, -1):
        if has_b[i]:
            nxt = i
        first_at_or_after[i] = nxt

    closed_at_open = [False] * seq_len
    for i in range(seq_len):
        nb = first_at_or_after[i + 1] if i + 1 < seq_len else seq_len
        next_closes = nb < seq_len and close_first[nb]
        closed_at_open[i] = opens[i] and (next_closes if inside_after[i] else self_closed[i])

    silent = [False] * seq_len
    unit = [-1] * seq_len
    last_open = -1
    cur_unit = -1
    for i in range(seq_len):
        if opens[i]:
            last_open = i
        unit_closed = last_open >= 0 and closed_at_open[last_open]
        if (inside_before[i] or opens[i]) and unit_closed:
            if opens[i]:
                cur_unit += 1
            unit[i] = cur_unit
            silent[i] = True

    base_vocab = int(cfg.get("text_vocab_size", 102400))
    special = _resolve_text_special_tokens(cfg)
    id_map = {tok: base_vocab + idx for idx, tok in enumerate(special)}
    pairs = [
        (oid, id_map["</" + tok[1:]])
        for tok, oid in id_map.items()
        if tok.startswith("<") and not tok.startswith("</") and ("</" + tok[1:]) in id_map
    ]
    scope_sources = [[-1] * len(pairs) for _ in range(seq_len)]
    for k, (oid, cid) in enumerate(pairs):
        stack: list[int] = []
        for i, tid in enumerate(text_ids):
            if tid == oid:
                silent[i] = True
                stack.append(i)
            elif tid == cid:
                silent[i] = True
                if stack:
                    stack.pop()
            elif stack:
                scope_sources[i][k] = stack[-1]

    if (
        not bool(torch.isfinite(h_flat).all())
        or not bool(torch.isfinite(tok_logits).all())
        or not bool(torch.isfinite(scope_alpha).all())
    ):
        raise ValueError("Non-finite duration predictor outputs")
    frames = F.softplus(tok_logits.float())
    alpha_f = scope_alpha.float()
    total = 0.0
    for i in range(seq_len):
        if silent[i]:
            continue
        lr = sum(float(alpha_f[src]) for src in scope_sources[i] if src >= 0)
        if not math.isfinite(lr):
            raise ValueError(f"Non-finite duration scope log-rate: {lr!r}")
        lr = max(-3.0, min(3.0, lr))
        total += float(frames[i]) * math.exp(lr)

    if cur_unit >= 0:
        for u in range(cur_unit + 1):
            members = [i for i, uid in enumerate(unit) if uid == u]
            mean_h = h_flat[members].float().mean(dim=0, keepdim=True)
            u_logit = F.linear(
                _rms_norm(mean_h, sd[f"{dp}.unit_out_norm.weight"], eps),
                sd[f"{dp}.unit_out_proj.weight"],
                sd[f"{dp}.unit_out_proj.bias"],
            ).squeeze()
            if not bool(torch.isfinite(u_logit).all()):
                raise ValueError("Non-finite duration unit logit")
            total += float(F.softplus(u_logit))
    if not math.isfinite(total):
        raise ValueError(f"Non-finite predicted duration total: {total!r}")
    return max(0.0, total)


_DEFAULT_V5_TEXT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<whisper>",
    "</whisper>",
    "<emphasis>",
    "</emphasis>",
    "<soft>",
    "</soft>",
    "<fast>",
    "</fast>",
    "<slow>",
    "</slow>",
    "<stress>",
    "</stress>",
    "<forceful>",
    "</forceful>",
)

_DEFAULT_MODERNBERT_CONFIG: dict = {
    "model_type": "modernbert",
    "vocab_size": 102414,
    "hidden_size": 768,
    "intermediate_size": 3072,
    "num_hidden_layers": 25,
    "num_attention_heads": 12,
    "hidden_activation": "gelu",
    "max_position_embeddings": 8192,
    "norm_eps": 1e-5,
    "norm_bias": False,
    "attention_bias": False,
    "mlp_bias": False,
    "local_attention": 128,
    "global_attn_every_n_layers": 3,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 3,
    "rope_parameters": {
        "full_attention": {"rope_type": "default", "rope_theta": 160000.0},
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
    },
}


def _resolve_text_special_tokens(cfg: dict) -> list[str]:
    if "text_special_tokens" not in cfg:
        return list(_DEFAULT_V5_TEXT_SPECIAL_TOKENS)
    raw = cfg["text_special_tokens"]
    if not isinstance(raw, list) or not all(isinstance(tok, str) for tok in raw):
        raise ValueError("Irodori-TTS text_special_tokens must be a list of strings")
    return list(raw)


def _resolve_modernbert_config(meta: dict[str, str]) -> dict:
    if "text_encoder_config_json" not in meta:
        return dict(_DEFAULT_MODERNBERT_CONFIG)
    raw = meta["text_encoder_config_json"]
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Irodori-TTS text_encoder_config_json must be a non-empty JSON object")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Irodori-TTS text_encoder_config_json must decode to a JSON object")
    return parsed


def _validate_modernbert_config_bounds(mb_raw: dict[str, Any], sd: dict[str, torch.Tensor]) -> None:
    def _pos_int(name: str, default: int, upper: int) -> int:
        val = mb_raw.get(name, default)
        if isinstance(val, bool) or not isinstance(val, int) or not 1 <= val <= upper:
            raise ValueError(f"Irodori-TTS ModernBERT {name} out of bounds: {val!r}")
        return val

    vocab_size = _pos_int("vocab_size", 50368, 1_048_576)
    hidden_size = _pos_int("hidden_size", 768, 65_536)
    intermediate_size = _pos_int("intermediate_size", 1152, 262_144)
    num_layers = _pos_int("num_hidden_layers", 22, 256)
    num_heads = _pos_int("num_attention_heads", 12, 512)
    _pos_int("max_position_embeddings", 8192, 65_536)
    if hidden_size % num_heads != 0:
        raise ValueError(
            "Irodori-TTS ModernBERT hidden_size must be divisible by num_attention_heads"
        )
    est_params = vocab_size * hidden_size + num_layers * (
        4 * hidden_size * hidden_size + 3 * hidden_size * intermediate_size
    )
    if est_params > 1_000_000_000:
        raise ValueError(
            f"Irodori-TTS ModernBERT estimated parameter count {est_params} exceeds 1B limit"
        )
    for prefix in ("pretrained_text_backbone.backbone.", "pretrained_caption_backbone.backbone."):
        tok_key = f"{prefix}embeddings.tok_embeddings.weight"
        if tok_key in sd and tuple(sd[tok_key].shape) != (vocab_size, hidden_size):
            raise ValueError(
                f"Irodori-TTS ModernBERT {tok_key} shape {tuple(sd[tok_key].shape)} "
                f"does not match ({vocab_size}, {hidden_size})"
            )
        wqkv_key = f"{prefix}layers.0.attn.Wqkv.weight"
        if wqkv_key in sd and tuple(sd[wqkv_key].shape) != (3 * hidden_size, hidden_size):
            raise ValueError(
                f"Irodori-TTS ModernBERT {wqkv_key} shape {tuple(sd[wqkv_key].shape)} "
                f"does not match ({3 * hidden_size}, {hidden_size})"
            )
        wi_key = f"{prefix}layers.0.mlp.Wi.weight"
        if wi_key in sd and tuple(sd[wi_key].shape) != (2 * intermediate_size, hidden_size):
            raise ValueError(
                f"Irodori-TTS ModernBERT {wi_key} shape {tuple(sd[wi_key].shape)} "
                f"does not match ({2 * intermediate_size}, {hidden_size})"
            )


def _round_half_up_nonneg(value: float) -> int:
    floored = math.floor(value)
    return int(floored) + (1 if (value - floored) >= 0.5 else 0)


def _manual_target_samples(
    seconds: float,
    *,
    sample_rate: int,
    min_frames: int,
    max_frames: int,
    hop_length: int,
) -> int:
    min_samples = min_frames * hop_length
    max_samples = max_frames * hop_length
    clamped_seconds = min(float(seconds), float(max_samples) / float(sample_rate))
    rounded = _round_half_up_nonneg(clamped_seconds * float(sample_rate))
    return max(min_samples, min(max_samples, rounded))


def _auto_duration_frames(
    predicted: float,
    *,
    min_frames: int,
    max_frames: int,
    duration_scale: float = 1.0,
) -> int:
    if not math.isfinite(predicted) or predicted < 0.0:
        raise ValueError(f"Non-finite or negative duration prediction: {predicted!r}")
    safe = min(float(predicted), float(max_frames) / float(duration_scale))
    clamped = max(float(min_frames), min(float(max_frames), safe * float(duration_scale)))
    return max(min_frames, min(max_frames, _round_half_up_nonneg(clamped)))


def _convert_checkpoint_tensors(
    sd_cpu: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    converted: dict[str, torch.Tensor] = {}
    for key, tensor in sd_cpu.items():
        if tensor.is_floating_point():
            out = tensor.to(device=device, dtype=torch.float32)
            if not bool(torch.isfinite(out).all()):
                raise ValueError(f"Non-finite checkpoint tensor after FP32 conversion: {key}")
            converted[key] = out
        else:
            converted[key] = tensor.to(device=device)
    return converted


def _find_flattening_point(latent: torch.Tensor, window: int = 20) -> int:
    total = int(latent.shape[0])
    if total <= 0 or window <= 0:
        return total

    def _is_flat(span: torch.Tensor) -> bool:
        return float(span.std(unbiased=False)) < 0.05 and abs(float(span.mean())) < 0.1

    cutoff = total
    while cutoff > 0:
        frame = latent[cutoff - 1 : cutoff]
        w = latent[cutoff - 1 : min(total, cutoff - 1 + window)]
        if _is_flat(frame) and _is_flat(w):
            cutoff -= 1
        else:
            break
    return cutoff


_MAX_ZIP_PKL_BYTES = 4 * 1024 * 1024
_MAX_ZIP_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024
_MAX_ZIP_TENSOR_BYTES = 512 * 1024 * 1024
_MAX_ZIP_DECODED_BYTES = 2 * 1024 * 1024 * 1024
_MAX_ZIP_ENTRIES = 4096
_MAX_ZIP_CD_BYTES = 4 * 1024 * 1024
_MAX_ZIP_KEY_LEN = 512
_MAX_ZIP_DICT_ENTRIES = 65_536
_MAX_ZIP_PICKLE_OPS = 500_000
_MAX_ZIP_STACK_DEPTH = 10_000
_MAX_ZIP_MEMO_ENTRIES = 200_000
_ALLOWED_ZIP_COMPRESS_TYPES = frozenset({zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED})
_STORAGE_KEY_RE = re.compile(r"^[0-9A-Za-z_.-]+$")
_TORCH_STORAGE_DTYPES: dict[str, torch.dtype] = {
    "FloatStorage": torch.float32,
    "HalfStorage": torch.float16,
    "BFloat16Storage": torch.bfloat16,
    "DoubleStorage": torch.float64,
    "LongStorage": torch.int64,
    "IntStorage": torch.int32,
    "ShortStorage": torch.int16,
    "CharStorage": torch.int8,
    "ByteStorage": torch.uint8,
    "BoolStorage": torch.bool,
}


def _validate_dict_key(key: Any) -> str:
    if isinstance(key, str):
        if len(key) > _MAX_ZIP_KEY_LEN:
            raise ValueError(f"DACVAE dictionary key exceeds {_MAX_ZIP_KEY_LEN} char limit")
        return key
    raise ValueError(f"Unsupported DACVAE dictionary key type: {type(key).__name__}")


def _validate_zip_eocd(stream: Any, path: Path) -> None:
    stream.seek(0, 2)
    file_size = stream.tell()
    if file_size < 22:
        raise ValueError(f"DACVAE checkpoint must be a ZIP archive: {path}")
    if file_size > _MAX_ZIP_ARCHIVE_BYTES:
        raise ValueError("DACVAE ZIP archive exceeds maximum file size limit")
    stream.seek(file_size - 22)
    eocd = stream.read(22)
    if len(eocd) != 22 or eocd[:4] != b"PK\x05\x06":
        raise ValueError(f"DACVAE checkpoint must be a comment-free ZIP archive: {path}")
    disk, cd_disk, n_disk, n_total, cd_size, cd_off, comment_len = struct.unpack_from(
        "<HHHHIIH", eocd, 4
    )
    if comment_len != 0:
        raise ValueError("ZIP archive comments are not supported for DACVAE checkpoints")
    has_zip64 = False
    end_boundary = file_size - 22
    if file_size >= 42:
        stream.seek(file_size - 42)
        loc = stream.read(20)
        if len(loc) == 20 and loc[:4] == b"PK\x06\x07":
            has_zip64 = True
            loc_disk, z64_off, total_disks = struct.unpack_from("<IQI", loc, 4)
            expected_z64_off = file_size - 98
            if file_size < 98 or loc_disk != 0 or total_disks != 1 or z64_off != expected_z64_off:
                raise ValueError("Unsupported or malformed ZIP64 locator in DACVAE archive")
            end_boundary = expected_z64_off
            stream.seek(expected_z64_off)
            z64 = stream.read(56)
            if len(z64) != 56 or z64[:4] != b"PK\x06\x06":
                raise ValueError("Malformed ZIP64 EOCD record in DACVAE archive")
            rec_sz, _vm, _vn, z_disk, z_cd_disk, z_n_disk, z_n_total, z_cd_size, z_cd_off = (
                struct.unpack_from("<QHHIIQQQQ", z64, 4)
            )
            if rec_sz != 44:
                raise ValueError("Unsupported ZIP64 EOCD record size in DACVAE archive")
            disk, cd_disk, n_disk, n_total, cd_size, cd_off = (
                z_disk,
                z_cd_disk,
                z_n_disk,
                z_n_total,
                z_cd_size,
                z_cd_off,
            )
    if not has_zip64 and (n_total == 0xFFFF or cd_size == 0xFFFFFFFF or cd_off == 0xFFFFFFFF):
        raise ValueError("Truncated ZIP64 metadata in DACVAE archive")
    if disk != 0 or cd_disk != 0 or n_disk != n_total:
        raise ValueError("Multi-disk ZIP archives are not supported for DACVAE checkpoints")
    if n_total > _MAX_ZIP_ENTRIES:
        raise ValueError(f"DACVAE ZIP entry count {n_total} exceeds limit {_MAX_ZIP_ENTRIES}")
    if cd_size > _MAX_ZIP_CD_BYTES or cd_off + cd_size != end_boundary:
        raise ValueError("DACVAE ZIP central directory offset or size is invalid")
    stream.seek(cd_off)
    cd_bytes = stream.read(cd_size)
    if len(cd_bytes) != cd_size:
        raise ValueError("Truncated DACVAE ZIP central directory")
    pos = 0
    actual_entries = 0
    while pos < cd_size:
        if pos + 46 > cd_size or cd_bytes[pos : pos + 4] != b"PK\x01\x02":
            raise ValueError("Malformed DACVAE ZIP central directory entry")
        name_len, extra_len, cmt_len = struct.unpack_from("<HHH", cd_bytes, pos + 28)
        step = 46 + name_len + extra_len + cmt_len
        if pos + step > cd_size:
            raise ValueError("Truncated DACVAE ZIP central directory entry")
        actual_entries += 1
        if actual_entries > _MAX_ZIP_ENTRIES:
            raise ValueError(
                f"DACVAE ZIP entry count {actual_entries} exceeds limit {_MAX_ZIP_ENTRIES}"
            )
        pos += step
    if actual_entries != n_total:
        raise ValueError(
            f"DACVAE ZIP central directory entry count {actual_entries} does not match EOCD {n_total}"
        )
    stream.seek(0)


def _read_zip_member_bounded(
    zf: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int, label: str
) -> bytes:
    if info.compress_type not in _ALLOWED_ZIP_COMPRESS_TYPES:
        raise ValueError(
            f"Unsupported ZIP compression method {info.compress_type} for DACVAE {label}"
        )
    chunks: list[bytes] = []
    total = 0
    with zf.open(info, "r") as stream:
        while True:
            step = min(65536, limit + 1 - total)
            chunk = stream.read(step)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise ValueError(f"DACVAE {label} exceeds {limit} byte limit")
            chunks.append(chunk)
    return b"".join(chunks)


def _rebuild_torch_tensor(
    storage: tuple[torch.dtype, torch.Tensor, int],
    storage_offset: Any,
    size: Any,
    stride: Any,
    _requires_grad: Any,
    _backward_hooks: Any,
    *,
    remaining_decoded_bytes: int,
) -> tuple[torch.Tensor, int]:
    dtype, base, numel = storage
    if (
        isinstance(storage_offset, bool)
        or not isinstance(storage_offset, int)
        or storage_offset < 0
    ):
        raise ValueError(
            f"Invalid DACVAE tensor storage_offset type: {type(storage_offset).__name__}"
        )
    if not isinstance(size, tuple) or not isinstance(stride, tuple) or len(size) != len(stride):
        raise ValueError("Invalid DACVAE tensor size/stride metadata")
    dims: list[int] = []
    strides: list[int] = []
    for dim, st in zip(size, stride, strict=True):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise ValueError(f"Invalid DACVAE tensor dimension type: {type(dim).__name__}")
        if isinstance(st, bool) or not isinstance(st, int) or st < 0:
            raise ValueError(f"Invalid DACVAE tensor stride type: {type(st).__name__}")
        dims.append(dim)
        strides.append(st)
    if any(d == 0 for d in dims):
        return torch.empty(tuple(dims), dtype=dtype), 0
    logical_elems = math.prod(dims)
    if logical_elems > numel:
        raise ValueError(
            f"DACVAE tensor logical size exceeds backing storage: {logical_elems} > {numel}"
        )
    decoded_bytes = logical_elems * dtype.itemsize
    if decoded_bytes > _MAX_ZIP_TENSOR_BYTES:
        raise ValueError(
            f"DACVAE tensor decoded size {decoded_bytes} exceeds per-tensor limit "
            f"{_MAX_ZIP_TENSOR_BYTES}"
        )
    if decoded_bytes > remaining_decoded_bytes:
        raise ValueError("DACVAE cumulative decoded tensor bytes exceed archive limit")
    max_idx = storage_offset + sum((d - 1) * s for d, s in zip(dims, strides, strict=True))
    if max_idx >= numel:
        raise ValueError(
            f"DACVAE tensor slice out of storage bounds: max_idx={max_idx}, numel={numel}"
        )
    return base.as_strided(tuple(dims), tuple(strides), storage_offset).clone(), decoded_bytes


def _read_torch_zip_checkpoint(path: Path) -> dict[str, Any]:
    """Read a PyTorch ZIP checkpoint without invoking pickle or torch.load."""
    with path.open("rb") as raw_file:
        _validate_zip_eocd(raw_file, path)
        return _read_torch_zip_stream(raw_file, path)


def _read_torch_zip_stream(raw_file: Any, path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(raw_file, "r") as zf:
        infos = zf.infolist()
        if len(infos) > _MAX_ZIP_ENTRIES:
            raise ValueError(
                f"DACVAE ZIP entry count {len(infos)} exceeds limit {_MAX_ZIP_ENTRIES}"
            )
        total_declared = 0
        pkl_members: list[zipfile.ZipInfo] = []
        members_by_name: dict[str, zipfile.ZipInfo] = {}
        for info in infos:
            name = info.filename
            if name.startswith("/") or "\\" in name or ".." in PurePosixPath(name).parts:
                raise ValueError(f"Unsafe ZIP member path in DACVAE archive: {name!r}")
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError(f"Symlink entry disallowed in DACVAE archive: {name!r}")
            if info.compress_type not in _ALLOWED_ZIP_COMPRESS_TYPES:
                raise ValueError(
                    f"Unsupported ZIP compression method {info.compress_type} in DACVAE archive"
                )
            total_declared += info.file_size
            if total_declared > _MAX_ZIP_ARCHIVE_BYTES:
                raise ValueError("DACVAE ZIP archive exceeds maximum uncompressed size limit")
            if name in members_by_name:
                raise ValueError(f"Duplicate ZIP member name in DACVAE archive: {name!r}")
            members_by_name[name] = info
            if PurePosixPath(name).name == "data.pkl":
                pkl_members.append(info)

        if len(pkl_members) != 1:
            raise ValueError(f"DACVAE archive must contain exactly one data.pkl: {path}")
        pkl_info = pkl_members[0]
        if pkl_info.file_size > _MAX_ZIP_PKL_BYTES:
            raise ValueError(f"DACVAE data.pkl exceeds {_MAX_ZIP_PKL_BYTES} byte limit")
        root = str(PurePosixPath(pkl_info.filename).parent)
        prefix = "" if root in ("", ".") else f"{root}/"

        bo_info = members_by_name.get(f"{prefix}byteorder")
        if bo_info is not None:
            bo = _read_zip_member_bounded(zf, bo_info, 64, "byteorder").strip()
            if bo != b"little":
                raise ValueError(f"Unsupported DACVAE byteorder {bo!r}; expected little-endian")

        pkl_bytes = _read_zip_member_bounded(zf, pkl_info, _MAX_ZIP_PKL_BYTES, "data.pkl")
        bytes_read = len(pkl_bytes)
        decoded_bytes_total = 0
        storages: dict[str, tuple[torch.dtype, torch.Tensor, int]] = {}
        mark = object()
        stack: list[Any] = []
        memo: dict[int, Any] = {}
        op_count = 0

        def _pop() -> Any:
            if not stack:
                raise ValueError("Malformed DACVAE archive: stack underflow")
            val = stack.pop()
            if val is mark:
                raise ValueError("Malformed DACVAE archive: unexpected MARK on stack")
            return val

        def _peek() -> Any:
            if not stack or stack[-1] is mark:
                raise ValueError("Malformed DACVAE archive: missing stack operand")
            return stack[-1]

        def _push(val: Any) -> None:
            if len(stack) >= _MAX_ZIP_STACK_DEPTH:
                raise ValueError("DACVAE data.pkl exceeds maximum stack depth")
            stack.append(val)

        total_dict_entries = 0

        def _memo_set(idx: int, val: Any) -> None:
            if (
                isinstance(idx, bool)
                or not isinstance(idx, int)
                or idx < 0
                or idx >= _MAX_ZIP_MEMO_ENTRIES
            ):
                raise ValueError("DACVAE data.pkl memo index out of bounds")
            if idx not in memo and len(memo) >= _MAX_ZIP_MEMO_ENTRIES:
                raise ValueError("DACVAE data.pkl exceeds maximum memo entries")
            memo[idx] = val

        def _dict_insert(target: dict[str, Any], key: Any, val: Any) -> None:
            nonlocal total_dict_entries
            vkey = _validate_dict_key(key)
            if vkey not in target:
                total_dict_entries += 1
                if total_dict_entries > _MAX_ZIP_DICT_ENTRIES:
                    raise ValueError("DACVAE dictionary entry limit exceeded")
            target[vkey] = val

        def _pop_mark() -> list[Any]:
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx] is mark:
                    items = stack[idx + 1 :]
                    del stack[idx:]
                    return items
            raise ValueError("Malformed DACVAE archive: unmatched MARK")

        def _resolve_global(mod: str, name: str) -> Any:
            if mod == "collections" and name == "OrderedDict":
                return ("global", "OrderedDict")
            if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                return ("global", "_rebuild_tensor_v2")
            if mod == "torch" and name in _TORCH_STORAGE_DTYPES:
                return ("storage_dtype", _TORCH_STORAGE_DTYPES[name])
            raise ValueError(f"Disallowed global {mod}.{name} in DACVAE archive")

        stopped = False
        for op, arg, _ in pickletools.genops(pkl_bytes):
            op_count += 1
            if op_count > _MAX_ZIP_PICKLE_OPS:
                raise ValueError("DACVAE data.pkl exceeds maximum opcode limit")
            name = op.name
            if name in ("PROTO", "FRAME"):
                continue
            if name == "STOP":
                stopped = True
                break
            if name == "MARK":
                _push(mark)
            elif name == "EMPTY_DICT":
                _push({})
            elif name == "EMPTY_LIST":
                _push([])
            elif name == "EMPTY_TUPLE":
                _push(())
            elif name == "TUPLE":
                _push(tuple(_pop_mark()))
            elif name == "TUPLE1":
                _push((_pop(),))
            elif name == "TUPLE2":
                b, a = _pop(), _pop()
                _push((a, b))
            elif name == "TUPLE3":
                c, b, a = _pop(), _pop(), _pop()
                _push((a, b, c))
            elif name == "APPEND":
                val = _pop()
                target = _peek()
                if not isinstance(target, list):
                    raise ValueError("Malformed APPEND target in DACVAE archive")
                target.append(val)
            elif name == "APPENDS":
                items = _pop_mark()
                target = _peek()
                if not isinstance(target, list):
                    raise ValueError("Malformed APPENDS target in DACVAE archive")
                target.extend(items)
            elif name == "SETITEM":
                val = _pop()
                key = _pop()
                target = _peek()
                if not isinstance(target, dict):
                    raise ValueError("Malformed SETITEM target in DACVAE archive")
                _dict_insert(target, key, val)
            elif name == "SETITEMS":
                items = _pop_mark()
                if len(items) % 2 != 0:
                    raise ValueError("Malformed SETITEMS in DACVAE archive")
                target = _peek()
                if not isinstance(target, dict):
                    raise ValueError("Malformed SETITEMS target in DACVAE archive")
                for i in range(0, len(items), 2):
                    _dict_insert(target, items[i], items[i + 1])
            elif name == "NEWTRUE":
                _push(True)
            elif name == "NEWFALSE":
                _push(False)
            elif name == "NONE":
                _push(None)
            elif name in (
                "BININT",
                "BININT1",
                "BININT2",
                "INT",
                "LONG1",
                "BINFLOAT",
                "SHORT_BINUNICODE",
                "BINUNICODE",
            ):
                _push(arg)
            elif name in ("BINGET", "LONG_BINGET"):
                if arg not in memo:
                    raise ValueError(f"Unknown memo index {arg!r} in DACVAE archive")
                _push(memo[arg])
            elif name in ("BINPUT", "LONG_BINPUT"):
                _memo_set(arg, _peek())
            elif name == "MEMOIZE":
                _memo_set(len(memo), _peek())
            elif name == "GLOBAL":
                if not isinstance(arg, str) or " " not in arg:
                    raise ValueError("Malformed GLOBAL opcode in DACVAE archive")
                mod, attr = arg.split(" ", 1)
                _push(_resolve_global(mod, attr))
            elif name == "STACK_GLOBAL":
                attr = _pop()
                mod = _pop()
                if not isinstance(mod, str) or not isinstance(attr, str):
                    raise ValueError("Malformed STACK_GLOBAL in DACVAE archive")
                _push(_resolve_global(mod, attr))
            elif name == "BINPERSID":
                pid = _pop()
                if (
                    not isinstance(pid, tuple)
                    or len(pid) != 5
                    or pid[0] != "storage"
                    or not isinstance(pid[1], tuple)
                    or len(pid[1]) != 2
                    or pid[1][0] != "storage_dtype"
                    or not isinstance(pid[2], str)
                    or not _STORAGE_KEY_RE.fullmatch(pid[2])
                    or isinstance(pid[4], bool)
                    or not isinstance(pid[4], int)
                    or pid[4] < 0
                ):
                    raise ValueError(
                        f"Unsupported storage descriptor in DACVAE archive: {type(pid).__name__}"
                    )
                dtype: torch.dtype = pid[1][1]
                key: str = pid[2]
                numel: int = pid[4]
                if key in storages:
                    cached_dtype, _, cached_numel = storages[key]
                    if cached_dtype != dtype or cached_numel != numel:
                        raise ValueError(
                            f"Conflicting storage descriptor for key {key!r}: "
                            f"({dtype}, {numel}) vs ({cached_dtype}, {cached_numel})"
                        )
                else:
                    member_name = f"{prefix}data/{key}"
                    if member_name not in members_by_name:
                        raise ValueError(
                            f"Missing storage member {member_name!r} in DACVAE archive"
                        )
                    expected_bytes = numel * dtype.itemsize
                    remaining = _MAX_ZIP_ARCHIVE_BYTES - bytes_read
                    if expected_bytes > remaining:
                        raise ValueError("DACVAE storage exceeds archive byte budget")
                    raw = _read_zip_member_bounded(
                        zf, members_by_name[member_name], expected_bytes, f"storage {key!r}"
                    )
                    if len(raw) != expected_bytes:
                        raise ValueError(
                            f"DACVAE storage {key!r} size mismatch: {len(raw)} vs {expected_bytes}"
                        )
                    bytes_read += len(raw)
                    base = (
                        torch.empty((0,), dtype=dtype)
                        if numel == 0
                        else torch.frombuffer(bytearray(raw), dtype=dtype)
                    )
                    storages[key] = (dtype, base, numel)
                _push(storages[key])
            elif name == "REDUCE":
                args = _pop()
                fn = _pop()
                if fn == ("global", "OrderedDict"):
                    if args != ():
                        raise ValueError("Unsupported OrderedDict arguments in DACVAE archive")
                    _push({})
                elif fn == ("global", "_rebuild_tensor_v2"):
                    if not isinstance(args, tuple) or len(args) < 6:
                        raise ValueError("Invalid _rebuild_tensor_v2 arguments in DACVAE archive")
                    tensor, tensor_bytes = _rebuild_torch_tensor(
                        *args[:6],
                        remaining_decoded_bytes=_MAX_ZIP_DECODED_BYTES - decoded_bytes_total,
                    )
                    decoded_bytes_total += tensor_bytes
                    _push(tensor)
                else:
                    raise ValueError(
                        f"Disallowed REDUCE callable in DACVAE archive: {type(fn).__name__}"
                    )
            elif name == "BUILD":
                state = _pop()
                target = _peek()
                if state in ({}, (None, {})):
                    continue
                if (
                    isinstance(target, dict)
                    and isinstance(state, dict)
                    and set(state.keys()) <= {"_metadata"}
                ):
                    continue
                raise ValueError(
                    f"Unsupported BUILD state in DACVAE archive: {type(state).__name__}"
                )
            else:
                raise ValueError(f"Disallowed opcode {name!r} in DACVAE archive")

        if not stopped or len(stack) != 1 or not isinstance(stack[0], dict):
            raise ValueError(f"Unexpected DACVAE checkpoint payload in {path}")
        return stack[0]


_MAX_DACVAE_SAMPLE_RATE = 192_000
_MAX_DACVAE_DECODER_STAGES = 16
_MAX_DACVAE_DECODER_STRIDE = 64
_MAX_DACVAE_HOP_LENGTH = 65_536
_MAX_DACVAE_DECODE_SAMPLES = 16 * 1024 * 1024
_MAX_REF_LATENT_FRAMES = 65_536
_MAX_REF_LATENT_DIM = 4096
_MAX_REF_LATENT_ELEMS = 16 * 1024 * 1024
_MAX_REF_STEPS = 1000


def _parse_dacvae_geometry(payload: dict[str, Any]) -> tuple[int, int, tuple[int, ...]]:
    meta = payload.get("metadata")
    kwargs = meta.get("kwargs") if isinstance(meta, dict) else None
    if not isinstance(kwargs, dict):
        raise ValueError("DACVAE checkpoint missing metadata.kwargs")
    sample_rate = kwargs.get("sample_rate")
    rates = kwargs.get("decoder_rates")
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int)
        or sample_rate <= 0
        or sample_rate > _MAX_DACVAE_SAMPLE_RATE
    ):
        raise ValueError(f"Invalid DACVAE sample_rate: {sample_rate!r}")
    if (
        not isinstance(rates, (list, tuple))
        or not rates
        or len(rates) > _MAX_DACVAE_DECODER_STAGES
        or any(
            isinstance(r, bool)
            or not isinstance(r, int)
            or r <= 0
            or r > _MAX_DACVAE_DECODER_STRIDE
            for r in rates
        )
    ):
        raise ValueError(f"Invalid DACVAE decoder_rates: {rates!r}")
    hop_length = 1
    for r in rates:
        hop_length *= r
        if hop_length > _MAX_DACVAE_HOP_LENGTH:
            raise ValueError(
                f"DACVAE hop_length {hop_length} exceeds limit {_MAX_DACVAE_HOP_LENGTH}"
            )
    return sample_rate, hop_length, tuple(rates)


def _parse_dacvae_audio_params(payload: dict[str, Any]) -> tuple[int, int]:
    sample_rate, hop_length, _rates = _parse_dacvae_geometry(payload)
    return sample_rate, hop_length


def _resolve_manual_duration_from_payload(
    seconds: float,
    dacvae_payload: dict[str, Any],
    *,
    min_frames: int,
    max_frames: int,
) -> tuple[int, int]:
    sample_rate, hop_length = _parse_dacvae_audio_params(dacvae_payload)
    target_samples = _manual_target_samples(
        seconds,
        sample_rate=sample_rate,
        min_frames=min_frames,
        max_frames=max_frames,
        hop_length=hop_length,
    )
    num_frames = (target_samples + hop_length - 1) // hop_length
    return target_samples, num_frames


def _decode_dacvae(
    weights_path: Path,
    latents: torch.Tensor,
    device: torch.device,
    *,
    payload: dict[str, Any] | None = None,
) -> np.ndarray:
    if payload is None:
        payload = _read_torch_zip_checkpoint(weights_path)
    _sample_rate, hop_length, rates = _parse_dacvae_geometry(payload)
    num_frames = int(latents.shape[2])
    if num_frames <= 0 or num_frames * hop_length > _MAX_DACVAE_DECODE_SAMPLES:
        raise ValueError(
            f"DACVAE decoded output length {num_frames * hop_length} exceeds limit "
            f"{_MAX_DACVAE_DECODE_SAMPLES}"
        )
    sd = payload["state_dict"]

    def _fold_wn(prefix: str) -> torch.Tensor:
        g = sd[f"{prefix}.weight_g"].to(device=device, dtype=torch.float64)
        v = sd[f"{prefix}.weight_v"].to(device=device, dtype=torch.float64)
        norm = torch.linalg.vector_norm(v, dim=(1, 2), keepdim=True)
        if bool((norm == 0).any()) or not bool(torch.isfinite(norm).all()):
            raise ValueError(f"Zero or non-finite weight_norm for DACVAE tensor {prefix}")
        return (g * (v / norm)).to(dtype=torch.float32)

    def _conv_weight(prefix: str) -> torch.Tensor:
        has_g = f"{prefix}.weight_g" in sd
        has_v = f"{prefix}.weight_v" in sd
        has_w = f"{prefix}.weight" in sd
        if has_g != has_v:
            raise ValueError(
                f"Incomplete weight_norm tensors for DACVAE convolution {prefix}: "
                f"weight_g={has_g}, weight_v={has_v}"
            )
        if has_g and has_w:
            raise ValueError(
                f"Ambiguous DACVAE convolution weights for {prefix}: "
                "both plain weight and weight_norm tensors are present"
            )
        if has_g:
            return _fold_wn(prefix)
        return sd[f"{prefix}.weight"].to(device=device, dtype=torch.float32)

    def _conv1d(
        x: torch.Tensor, prefix: str, *, stride: int = 1, dilation: int = 1, padding: int = 0
    ):
        w = _conv_weight(prefix)
        b = sd[f"{prefix}.bias"].to(device=device, dtype=torch.float32)
        return F.conv1d(x, w, b, stride=stride, padding=padding, dilation=dilation)

    def _conv_t1d(x: torch.Tensor, prefix: str, *, stride: int, padding: int):
        w = _conv_weight(prefix)
        b = sd[f"{prefix}.bias"].to(device=device, dtype=torch.float32)
        return F.conv_transpose1d(x, w, b, stride=stride, padding=padding)

    def _snake(x: torch.Tensor, key: str) -> torch.Tensor:
        a = sd[key].to(device=device, dtype=torch.float32)
        return x + (torch.sin(a * x) ** 2) / (a + 1e-9)

    x = latents.to(device=device, dtype=torch.float32)
    x = _conv1d(x, "quantizer.out_proj", stride=1, padding=0)
    x = _conv1d(x, "decoder.model.0", stride=1, padding=3)
    for stage_idx, stride in enumerate(rates, start=1):
        sp = f"decoder.model.{stage_idx}.block"
        x = _snake(x, f"{sp}.0.alpha")
        x = _conv_t1d(x, f"{sp}.1", stride=stride, padding=(stride + 1) // 2)
        for ru_idx, dilation in ((4, 1), (5, 3), (8, 9)):
            rp = f"{sp}.{ru_idx}.block"
            y = _snake(x, f"{rp}.0.alpha")
            y = _conv1d(y, f"{rp}.1", stride=1, dilation=dilation, padding=3 * dilation)
            y = _snake(y, f"{rp}.2.alpha")
            y = _conv1d(y, f"{rp}.3", stride=1, padding=0)
            x = x + y
    x = _snake(x, "decoder.wm_model.encoder_block.pre.0.alpha")
    x = _conv1d(x, "decoder.wm_model.encoder_block.pre.1", stride=1, padding=3)
    x = torch.tanh(x)
    return x.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)


@torch.inference_mode()
def run_reference(
    model_dir: Path,
    dacvae_path: Path,
    text: str,
    *,
    seed: int = 42,
    num_steps: int = 40,
    seconds: float = 0.0,
    voice_caption: str = "",
    style_caption: str = "",
) -> tuple[np.ndarray, dict]:
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        return _run_reference_impl(
            model_dir,
            dacvae_path,
            text,
            seed=seed,
            num_steps=num_steps,
            seconds=seconds,
            voice_caption=voice_caption,
            style_caption=style_caption,
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def _run_reference_impl(
    model_dir: Path,
    dacvae_path: Path,
    text: str,
    *,
    seed: int = 42,
    num_steps: int = 40,
    seconds: float = 0.0,
    voice_caption: str = "",
    style_caption: str = "",
) -> tuple[np.ndarray, dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = model_dir / "model.safetensors"
    meta = _read_safetensors_meta(ckpt_path)
    cfg = json.loads(meta["config_json"])
    mb_raw = _resolve_modernbert_config(meta)
    eps = float(cfg.get("norm_eps", 1e-5))
    num_layers = int(cfg["num_layers"])
    num_heads = int(cfg["num_heads"])
    model_dim = int(cfg["model_dim"])
    latent_dim = int(cfg["latent_dim"])
    timestep_embed_dim = int(cfg.get("timestep_embed_dim", 512))
    if (
        not 1 <= num_layers <= 256
        or not 1 <= num_heads <= 512
        or not 1 <= model_dim <= 65_536
        or model_dim % num_heads != 0
        or not 1 <= latent_dim <= _MAX_REF_LATENT_DIM
        or not 2 <= timestep_embed_dim <= 65_536
        or timestep_embed_dim % 2 != 0
        or not 1 <= num_steps <= _MAX_REF_STEPS
    ):
        raise ValueError("Irodori-TTS reference checkpoint geometry or step count exceeds bounds")
    head_dim = model_dim // num_heads

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer" / "tokenizer.json"))
    bos_id = int(mb_raw.get("bos_token_id", 1))
    norm_text = _normalize_text(text, preserve_tags=True)

    def _encode_str(s: str) -> list[int]:
        ids = tokenizer.encode(s, add_special_tokens=False).ids
        return ([bos_id] + ids) if cfg.get("text_add_bos", True) else ids

    text_ids = _encode_str(norm_text)
    untagged_str = _tag_dropout(norm_text)
    untagged_ids = _encode_str(untagged_str) if untagged_str is not None else []
    voice_trimmed = voice_caption.strip()
    style_trimmed = style_caption.strip()
    voice_ids = _encode_str(f"Voice: {voice_trimmed}") if voice_trimmed else []
    style_ids = _encode_str(f"Style: {style_trimmed}") if style_trimmed else []

    sd_cpu = load_file(str(ckpt_path), device="cpu")
    sd = _convert_checkpoint_tensors(sd_cpu, device)
    _validate_modernbert_config_bounds(mb_raw, sd)

    # Text ModernBERT backbone.
    mb_cfg = ModernBertConfig(**mb_raw)
    mb_cfg._attn_implementation = "eager"
    text_backbone = ModernBertModel(mb_cfg).to(device=device, dtype=torch.float32).eval()
    prefix = "pretrained_text_backbone.backbone."
    text_backbone.load_state_dict(
        {k[len(prefix) :]: v.float() for k, v in sd.items() if k.startswith(prefix)}, strict=True
    )

    def _encode_states(
        backbone: ModernBertModel, ids: list[int], proj_prefix: str, norm_prefix: str
    ) -> torch.Tensor:
        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        mask_t = torch.ones_like(ids_t, dtype=torch.bool)
        out = backbone(input_ids=ids_t, attention_mask=mask_t).last_hidden_state.float()
        out = out * mask_t[:, :, None].float()
        return _run_condition_projector(sd, proj_prefix, norm_prefix, out, mask_t, eps)

    text_states = _encode_states(text_backbone, text_ids, "text_encoder", "text_norm")
    untagged_states = (
        _encode_states(text_backbone, untagged_ids, "text_encoder", "text_norm")
        if untagged_ids
        else None
    )
    del text_backbone

    voice_states = None
    style_states = None
    if voice_ids or style_ids:
        cap_backbone = ModernBertModel(mb_cfg).to(device=device, dtype=torch.float32).eval()
        cap_prefix = "pretrained_caption_backbone.backbone."
        cap_backbone.load_state_dict(
            {k[len(cap_prefix) :]: v.float() for k, v in sd.items() if k.startswith(cap_prefix)},
            strict=True,
        )
        if voice_ids:
            voice_states = _encode_states(
                cap_backbone, voice_ids, "caption_encoder", "caption_norm"
            )
        if style_ids:
            style_states = _encode_states(cap_backbone, style_ids, "style_encoder", "style_norm")
        del cap_backbone

    sampling = cfg.get("sampling") or {}
    min_frames = int(sampling.get("min_frames", 25))
    max_frames = int(sampling.get("max_clip_frames", 1500))
    if not 1 <= min_frames <= max_frames <= _MAX_REF_LATENT_FRAMES:
        raise ValueError(
            f"Irodori-TTS reference frame bounds [{min_frames}, {max_frames}] exceed limit "
            f"{_MAX_REF_LATENT_FRAMES}"
        )
    dacvae_payload = _read_torch_zip_checkpoint(dacvae_path)
    _sample_rate, hop_length, _rates = _parse_dacvae_geometry(dacvae_payload)
    manual_target_samples = 0
    if seconds > 0.0:
        manual_target_samples, num_frames = _resolve_manual_duration_from_payload(
            seconds, dacvae_payload, min_frames=min_frames, max_frames=max_frames
        )
    else:
        cap_dim = int(cfg.get("caption_dim", 512))
        voice_vec = (
            voice_states.mean(dim=1)
            if voice_states is not None
            else torch.zeros((1, cap_dim), device=device)
        )
        style_vec = (
            style_states.mean(dim=1)
            if style_states is not None
            else torch.zeros((1, cap_dim), device=device)
        )
        pred_frames = _predict_duration_frames(sd, cfg, text_states, text_ids, voice_vec, style_vec)
        num_frames = _auto_duration_frames(
            pred_frames, min_frames=min_frames, max_frames=max_frames
        )
    num_frames = max(min_frames, min(max_frames, num_frames))
    if num_frames * latent_dim > _MAX_REF_LATENT_ELEMS:
        raise ValueError(
            f"Irodori-TTS reference latent allocation {num_frames * latent_dim} exceeds limit "
            f"{_MAX_REF_LATENT_ELEMS}"
        )
    if num_frames * hop_length > _MAX_DACVAE_DECODE_SAMPLES:
        raise ValueError(
            f"DACVAE decoded output length {num_frames * hop_length} exceeds limit "
            f"{_MAX_DACVAE_DECODE_SAMPLES}"
        )

    def _project_kv(
        states: torch.Tensor, cond_name: str
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        kvs = []
        for l in range(num_layers):
            ap = f"blocks.{l}.attention"
            k = F.linear(states, sd[f"{ap}.wk_{cond_name}.weight"]).reshape(
                1, -1, num_heads, head_dim
            )
            k = _rms_norm(k, sd[f"{ap}.k_norm.weight"], eps).transpose(1, 2)
            v = (
                F.linear(states, sd[f"{ap}.wv_{cond_name}.weight"])
                .reshape(1, -1, num_heads, head_dim)
                .transpose(1, 2)
            )
            kvs.append((k, v))
        return kvs

    text_kv = _project_kv(text_states, "text")
    untagged_kv = _project_kv(untagged_states, "text") if untagged_states is not None else None
    voice_kv = _project_kv(voice_states, "voice") if voice_states is not None else None
    style_kv = _project_kv(style_states, "style") if style_states is not None else None

    def _concat_kvs(
        *parts: list[tuple[torch.Tensor, torch.Tensor]] | None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        present = [p for p in parts if p is not None]
        if not present:
            return None
        return [
            (
                torch.cat([p[l][0] for p in present], dim=2),
                torch.cat([p[l][1] for p in present], dim=2),
            )
            for l in range(num_layers)
        ]

    half_t = int(cfg.get("timestep_embed_dim", 512)) // 2
    t_freqs = 1000.0 * torch.exp(
        -math.log(10000.0) * torch.arange(half_t, device=device, dtype=torch.float32) / half_t
    )
    positions = torch.arange(num_frames, device=device, dtype=torch.long)[None, :]

    def _dit_velocity(
        x_in: torch.Tensor, t_val: float, kv: list[tuple[torch.Tensor, torch.Tensor]] | None
    ) -> torch.Tensor:
        t_vec = torch.full((1,), t_val, device=device, dtype=torch.float32)
        ang = t_vec[:, None] * t_freqs[None, :]
        c = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)
        c = F.silu(F.linear(c, sd["cond_module.0.weight"]))
        c = F.silu(F.linear(c, sd["cond_module.2.weight"]))
        c = F.linear(c, sd["cond_module.4.weight"]).unsqueeze(1)
        shift_b, scale_b, gate_b = c.chunk(3, dim=-1)

        def _adaln(x_cur: torch.Tensor, pref: str) -> tuple[torch.Tensor, torch.Tensor]:
            sh = (
                F.linear(
                    F.linear(F.silu(shift_b), sd[f"{pref}.shift_down.weight"]),
                    sd[f"{pref}.shift_up.weight"],
                    sd[f"{pref}.shift_up.bias"],
                )
                + shift_b
            )
            sc = (
                F.linear(
                    F.linear(F.silu(scale_b), sd[f"{pref}.scale_down.weight"]),
                    sd[f"{pref}.scale_up.weight"],
                    sd[f"{pref}.scale_up.bias"],
                )
                + scale_b
            )
            ga = (
                F.linear(
                    F.linear(F.silu(gate_b), sd[f"{pref}.gate_down.weight"]),
                    sd[f"{pref}.gate_up.weight"],
                    sd[f"{pref}.gate_up.bias"],
                )
                + gate_b
            )
            return _rms_norm(x_cur, None, eps) * (1.0 + sc) + sh, torch.tanh(ga)

        x = F.linear(x_in, sd["in_proj.weight"], sd["in_proj.bias"])
        for l in range(num_layers):
            bp = f"blocks.{l}"
            ap = f"{bp}.attention"
            h, a_gate = _adaln(x, f"{bp}.attention_adaln")
            q = _rms_norm(
                F.linear(h, sd[f"{ap}.wq.weight"]).reshape(1, num_frames, num_heads, head_dim),
                sd[f"{ap}.q_norm.weight"],
                eps,
            )
            k = _rms_norm(
                F.linear(h, sd[f"{ap}.wk.weight"]).reshape(1, num_frames, num_heads, head_dim),
                sd[f"{ap}.k_norm.weight"],
                eps,
            )
            v = F.linear(h, sd[f"{ap}.wv.weight"]).reshape(1, num_frames, num_heads, head_dim)
            q = _half_rotary(q, positions).transpose(1, 2)
            k = _half_rotary(k, positions).transpose(1, 2)
            v = v.transpose(1, 2)
            if kv is not None:
                k = torch.cat([k, kv[l][0]], dim=2)
                v = torch.cat([v, kv[l][1]], dim=2)
            attn = (
                F.scaled_dot_product_attention(q, k, v)
                .transpose(1, 2)
                .reshape(1, num_frames, model_dim)
            )
            attn = attn * torch.sigmoid(F.linear(h, sd[f"{ap}.gate.weight"]))
            x = x + a_gate * F.linear(attn, sd[f"{ap}.wo.weight"])

            h, m_gate = _adaln(x, f"{bp}.mlp_adaln")
            mlp = F.linear(
                F.silu(F.linear(h, sd[f"{bp}.mlp.w1.weight"]))
                * F.linear(h, sd[f"{bp}.mlp.w3.weight"]),
                sd[f"{bp}.mlp.w2.weight"],
            )
            x = x + m_gate * mlp

        x = _rms_norm(x, sd["out_norm.weight"], eps)
        return F.linear(x, sd["out_proj.weight"], sd["out_proj.bias"])

    cond_kv = _concat_kvs(text_kv, voice_kv, style_kv)
    drop_text_kv = _concat_kvs(voice_kv, style_kv)
    drop_voice_kv = _concat_kvs(text_kv, style_kv) if voice_kv is not None else None
    drop_style_kv = _concat_kvs(text_kv, voice_kv) if style_kv is not None else None
    drop_tag_kv = _concat_kvs(untagged_kv, voice_kv, style_kv) if untagged_kv is not None else None

    x_t = torch.from_numpy(_splitmix64_noise(seed, (1, num_frames, latent_dim))).to(device)
    t_schedule = [float((1.0 - i / num_steps) * 0.999) for i in range(num_steps + 1)]
    cfg_scale_text, cfg_scale_voice, cfg_scale_style, cfg_scale_tag = 3.0, 3.0, 5.0, 5.0
    cfg_min_t, cfg_max_t = 0.5, 1.0
    cfg_min_t_voice, cfg_min_t_style, cfg_min_t_tag = 0.7, 0.7, 0.7

    for i in range(num_steps):
        t = t_schedule[i]
        dt = t_schedule[i + 1] - t
        v_cond = _dit_velocity(x_t, t, cond_kv)
        v = v_cond
        if cfg_min_t <= t <= cfg_max_t:
            v_null = _dit_velocity(x_t, t, drop_text_kv)
            v = v + cfg_scale_text * (v_cond - v_null)
        if drop_voice_kv is not None and cfg_min_t_voice <= t <= cfg_max_t:
            v_nv = _dit_velocity(x_t, t, drop_voice_kv)
            v = v + cfg_scale_voice * (v_cond - v_nv)
        if drop_style_kv is not None and cfg_min_t_style <= t <= cfg_max_t:
            v_ns = _dit_velocity(x_t, t, drop_style_kv)
            v = v + cfg_scale_style * (v_cond - v_ns)
        if drop_tag_kv is not None:
            tag_t = cfg_scale_tag if max(cfg_min_t_tag, cfg_min_t) <= t <= cfg_max_t else 0.0
            text_t = cfg_scale_text if cfg_min_t <= t <= cfg_max_t else 0.0
            coef = tag_t - text_t
            if coef != 0.0:
                v_untag = _dit_velocity(x_t, t, drop_tag_kv)
                v = v + coef * (v_cond - v_untag)
        x_t = x_t + v * dt

    if manual_target_samples > 0:
        active_frames = num_frames
    else:
        flat = _find_flattening_point(x_t[0])
        active_frames = flat if flat > 0 else num_frames
    latents_cf = x_t[:, :active_frames, :].transpose(1, 2).contiguous()
    pcm = _decode_dacvae(dacvae_path, latents_cf, device, payload=dacvae_payload)
    if manual_target_samples > 0 and pcm.size > manual_target_samples:
        pcm = pcm[:manual_target_samples]
    diag = {
        "text_ids": text_ids,
        "untagged_ids": untagged_ids,
        "voice_ids": voice_ids,
        "style_ids": style_ids,
        "num_frames": num_frames,
        "active_frames": active_frames,
        "num_samples": int(pcm.size),
    }
    return pcm, diag


def _resolve_safe_output_path(dest: Path, work_dir: Path, expected_suffix: str) -> Path:
    root = work_dir.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Output work directory does not exist: {work_dir}")
    allowed_roots = (Path(tempfile.gettempdir()).resolve(), Path.cwd().resolve())
    if not any(root == base or root.is_relative_to(base) for base in allowed_roots):
        raise ValueError(f"Refusing to write reference output outside temp/work directory: {root}")
    if dest.suffix != expected_suffix or not dest.name or dest.name in (".", ".."):
        raise ValueError(f"Reference output path must end with {expected_suffix!r}: {dest}")
    if dest.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink output path: {dest}")
    parent = dest.parent.resolve(strict=True)
    if parent != root:
        raise ValueError(f"Reference output path escapes test work directory {root}: {dest}")
    resolved = parent / dest.name
    if resolved.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink output path: {dest}")
    return resolved


def _open_exclusive_output(dest: Path, work_dir: Path, expected_suffix: str, mode: str):
    resolved = _resolve_safe_output_path(dest, work_dir, expected_suffix)
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    dir_fd = os.open(resolved.parent, dir_flags)
    try:
        file_fd = os.open(resolved.name, file_flags, 0o600, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    if "b" in mode:
        return os.fdopen(file_fd, mode)
    return os.fdopen(file_fd, mode, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("dacvae_weights", type=Path)
    parser.add_argument("prompt_file", type=Path)
    parser.add_argument("output_npy", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-steps", type=int, default=40)
    parser.add_argument("--seconds", type=float, default=0.0)
    parser.add_argument("--voice-caption", type=str, default="")
    parser.add_argument("--style-caption", type=str, default="")
    parser.add_argument("--diag-json", type=Path, default=None)
    args = parser.parse_args()

    work_dir = args.prompt_file.resolve(strict=True).parent
    _resolve_safe_output_path(args.output_npy, work_dir, ".npy")
    if args.diag_json is not None:
        _resolve_safe_output_path(args.diag_json, work_dir, ".json")

    text = args.prompt_file.read_text(encoding="utf-8")
    pcm, diag = run_reference(
        args.model_dir,
        args.dacvae_weights,
        text,
        seed=args.seed,
        num_steps=args.num_steps,
        seconds=args.seconds,
        voice_caption=args.voice_caption,
        style_caption=args.style_caption,
    )
    with _open_exclusive_output(args.output_npy, work_dir, ".npy", "wb") as npy_fh:
        np.save(npy_fh, pcm)
    if args.diag_json is not None:
        with _open_exclusive_output(args.diag_json, work_dir, ".json", "w") as diag_fh:
            diag_fh.write(json.dumps(diag))


if __name__ == "__main__":
    main()
