# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build and validate the serialized CLIP BPE tokenizer payload for OmDet-Turbo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import MAX_TEXT_LEN, MAX_TOKENIZER_BYTES, MAX_VOCAB_SIZE, MAX_VOCAB_TOKEN_BYTES, read_json

BOS_TOKEN = "<|startoftext|>"
EOS_TOKEN = "<|endoftext|>"
END_OF_WORD_SUFFIX = "</w>"


def _byte_encoder_symbols() -> list[str]:
    symbols: list[str] = []
    extra = 256
    for byte in range(256):
        if (33 <= byte <= 126) or (161 <= byte <= 172) or (byte >= 174):
            symbols.append(chr(byte))
        else:
            symbols.append(chr(extra))
            extra += 1
    return symbols


def _extract_token_content(value: Any, label: str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    raise ValueError(f"Invalid OmDet-Turbo tokenizer special token field: {label}")


def build_clip_tokenizer_json(
    model_dir: str | Path,
    *,
    expected_vocab_size: int,
    expected_max_length: int,
) -> bytes:
    """Assemble and validate the canonical CLIP BPE tokenizer JSON from checkpoint files."""
    if not (2 <= expected_max_length <= MAX_TEXT_LEN):
        raise ValueError(f"OmDet-Turbo max_length ({expected_max_length}) must be in [2, {MAX_TEXT_LEN}]")
    if not (1 <= expected_vocab_size <= MAX_VOCAB_SIZE):
        raise ValueError(f"OmDet-Turbo vocab_size ({expected_vocab_size}) exceeds runtime limit ({MAX_VOCAB_SIZE})")
    root = Path(model_dir)
    vocab_path = root / "vocab.json"
    merges_path = root / "merges.txt"
    tok_cfg_path = root / "tokenizer_config.json"
    for path in (vocab_path, merges_path, tok_cfg_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing OmDet-Turbo tokenizer file: {path}")

    tok_cfg = read_json(tok_cfg_path)
    tok_class = tok_cfg.get("tokenizer_class")
    if tok_class not in {"CLIPTokenizer", "CLIPTokenizerFast"}:
        raise ValueError(f"Unsupported OmDet-Turbo tokenizer_class: {tok_class!r}")
    if tok_cfg.get("do_lower_case", True) is not True:
        raise NotImplementedError("omdet_turbo requires do_lower_case=True")
    max_len = tok_cfg.get("model_max_length", expected_max_length)
    if type(max_len) is not int or max_len != expected_max_length:
        raise ValueError(
            f"tokenizer_config.json model_max_length ({max_len!r}) disagrees with config ({expected_max_length})"
        )
    if _extract_token_content(tok_cfg.get("bos_token", BOS_TOKEN), "bos_token") != BOS_TOKEN:
        raise ValueError("Unexpected OmDet-Turbo bos_token")
    for field in ("eos_token", "pad_token", "unk_token"):
        if _extract_token_content(tok_cfg.get(field, EOS_TOKEN), field) != EOS_TOKEN:
            raise ValueError(f"Unexpected OmDet-Turbo {field}")

    vocab = read_json(vocab_path)
    if len(vocab) != expected_vocab_size:
        raise ValueError(
            f"OmDet-Turbo vocab.json size ({len(vocab)}) disagrees with model vocab_size ({expected_vocab_size})"
        )
    seen_ids = [False] * expected_vocab_size
    for token, token_id in vocab.items():
        if not isinstance(token, str) or not token or len(token.encode("utf-8")) > MAX_VOCAB_TOKEN_BYTES:
            raise ValueError("OmDet-Turbo vocab.json contains an empty or oversized token")
        if type(token_id) is not int or not (0 <= token_id < expected_vocab_size):
            raise ValueError(f"OmDet-Turbo vocab.json has out-of-range id for {token!r}: {token_id!r}")
        if seen_ids[token_id]:
            raise ValueError(f"OmDet-Turbo vocab.json duplicates token id {token_id}")
        seen_ids[token_id] = True

    if BOS_TOKEN not in vocab or EOS_TOKEN not in vocab:
        raise ValueError("OmDet-Turbo vocab.json must define BOS and EOS tokens")
    bos_id = vocab[BOS_TOKEN]
    eos_id = vocab[EOS_TOKEN]
    for sym in _byte_encoder_symbols():
        if sym not in vocab or (sym + END_OF_WORD_SUFFIX) not in vocab:
            raise ValueError(f"OmDet-Turbo vocab.json is missing byte symbol {sym!r}")

    merges_raw = merges_path.read_text(encoding="utf-8").splitlines()
    merges: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()
    for line_idx, line in enumerate(merges_raw):
        if line_idx == 0 and line.startswith("#version:"):
            continue
        if not line:
            continue
        parts = line.split(" ")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"Invalid BPE merge rule at line {line_idx + 1}: {line!r}")
        left, right = parts
        if left not in vocab or right not in vocab or (left + right) not in vocab:
            raise ValueError(f"BPE merge rule references unknown token at line {line_idx + 1}: {line!r}")
        pair = (left, right)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate BPE merge rule at line {line_idx + 1}: {line!r}")
        seen_pairs.add(pair)
        merges.append(f"{left} {right}")

    payload = {
        "version": "1.0",
        "type": "clip_bpe",
        "max_length": expected_max_length,
        "bos_token": BOS_TOKEN,
        "bos_token_id": bos_id,
        "eos_token": EOS_TOKEN,
        "eos_token_id": eos_id,
        "pad_token_id": eos_id,
        "end_of_word_suffix": END_OF_WORD_SUFFIX,
        "vocab": vocab,
        "merges": merges,
    }
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_TOKENIZER_BYTES:
        raise ValueError(
            f"OmDet-Turbo serialized tokenizer ({len(encoded)} bytes) exceeds runtime limit ({MAX_TOKENIZER_BYTES})"
        )
    return encoded
