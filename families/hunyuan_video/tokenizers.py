# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export the published native text frontend assets."""

import json
from pathlib import Path

_CLIP_BPE_MERGES = 49152 - 256 - 2


def _llama_description(root: Path) -> dict:
    tokenizer_json = root / "tokenizer" / "tokenizer.json"
    if not tokenizer_json.is_file():
        raise FileNotFoundError(f"hunyuan_video missing Llama tokenizer.json: {tokenizer_json}")
    description = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    model = description.get("model") if isinstance(description, dict) else None
    if (
        not isinstance(description, dict)
        or not isinstance(model, dict)
        or description.get("normalizer") is not None
        or model.get("type") != "BPE"
        or model.get("unk_token") is not None
        or model.get("byte_fallback")
        or not model.get("ignore_merges")
    ):
        raise ValueError("hunyuan_video requires the published Llama byte BPE tokenizer")
    return description


def _clip_description(root: Path) -> dict:
    clip_dir = root / "tokenizer_2"
    vocab = json.loads((clip_dir / "vocab.json").read_text(encoding="utf-8"))
    lines = (clip_dir / "merges.txt").read_text(encoding="utf-8").splitlines()
    if len(lines) < 1 + _CLIP_BPE_MERGES:
        raise ValueError("hunyuan_video requires the published CLIP BPE merges table")
    pairs = [line.split() for line in lines[1 : 1 + _CLIP_BPE_MERGES]]
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError("hunyuan_video CLIP merges table contains a malformed merge entry")
    return dict(vocab=vocab, merges=pairs)


def _html_entities() -> dict[str, str]:
    try:
        from ftfy.chardata import HTML_ENTITIES
    except ModuleNotFoundError:
        import html.entities

        return {key: value for key, value in html.entities.html5.items() if key.endswith(";")}
    return {key[1:]: value for key, value in HTML_ENTITIES.items()}


def descriptions(root):
    root_path = Path(root)
    return _llama_description(root_path), _clip_description(root_path), _html_entities()
