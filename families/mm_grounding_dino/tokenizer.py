# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serialize the checkpoint's local WordPiece vocabulary for the native runtime."""

import json
from pathlib import Path


def build_wordpiece_tokenizer(model_dir: Path, *, embedding_rows: int | None = None) -> bytes:
    from transformers import BertTokenizer

    vocabulary = model_dir / "vocab.txt"
    if not vocabulary.is_file():
        raise FileNotFoundError(f"Missing MM Grounding DINO vocabulary: {vocabulary}")
    tokenizer = BertTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if embedding_rows is not None and max(tokenizer.get_vocab().values()) >= embedding_rows:
        raise ValueError("MM Grounding DINO vocabulary exceeds the text embedding table")
    serialized = tokenizer.backend_tokenizer.to_str()
    metadata = json.loads(serialized)
    base = metadata["model"]["vocab"]
    for token in metadata["added_tokens"]:
        if base.get(token["content"]) != token["id"]:
            raise ValueError("An added MM Grounding DINO token disagrees with the base vocabulary")
    return serialized.encode("utf-8")



def validate_phrase_tokens(serialized: bytes) -> None:
    vocab = json.loads(serialized)["model"]["vocab"]
    expected = {"[CLS]": 101, "[SEP]": 102, ".": 1012, "?": 1029}
    if any(vocab.get(token) != token_id for token, token_id in expected.items()):
        raise ValueError("MM Grounding DINO vocabulary uses unexpected phrase delimiter IDs")
