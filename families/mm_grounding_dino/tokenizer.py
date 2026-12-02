# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serialize the checkpoint's local WordPiece vocabulary for the native runtime."""

from pathlib import Path


def build_wordpiece_tokenizer(model_dir: Path) -> bytes:
    from transformers import BertTokenizer

    vocabulary = model_dir / "vocab.txt"
    if not vocabulary.is_file():
        raise FileNotFoundError(f"Missing MM Grounding DINO vocabulary: {vocabulary}")
    tokenizer = BertTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    return tokenizer.backend_tokenizer.to_str().encode("utf-8")
