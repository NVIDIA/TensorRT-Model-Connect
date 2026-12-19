# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use the checkpoint tokenizer to prepare native FlauBERT token-ID requests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def encode(checkpoint: Path, source: Path) -> list[int]:
    """Read a UTF-8 prompt and run the checkpoint's French Moses and BPE tokenizer."""
    from transformers import FlaubertTokenizer

    tokenizer = FlaubertTokenizer.from_pretrained(checkpoint, local_files_only=True)
    text = source.read_text(encoding="utf-8")
    return tokenizer(text, add_special_tokens=True)["input_ids"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="local Hugging Face snapshot")
    parser.add_argument("source", type=Path, help="UTF-8 prompt file")
    args = parser.parse_args()
    print(json.dumps(encode(args.checkpoint, args.source)))


if __name__ == "__main__":
    main()
