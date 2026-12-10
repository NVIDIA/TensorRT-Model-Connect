# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the offline Gemma BPE tokenizer used by PRX."""

import json

from tokenizers import Tokenizer

from .config import VOCAB_SIZE


def tokenizer_asset(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    model = data["model"]
    if (
        model["type"] != "BPE"
        or model["byte_fallback"] is not True
        or model.get("dropout") is not None
        or model.get("ignore_merges", False)
        or model.get("continuing_subword_prefix") is not None
        or model.get("end_of_word_suffix") is not None
        or data["pre_tokenizer"] is not None
        or data["normalizer"] != {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
        or data["post_processor"]["type"] != "TemplateProcessing"
        or data["post_processor"]["single"] != [{"Sequence": {"id": "A", "type_id": 0}}]
        or data["padding"] is not None
        or data["truncation"] is not None
    ):
        raise ValueError("Unsupported PRX tokenizer profile")
    tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
    if tokenizer.get_vocab_size() != VOCAB_SIZE or tokenizer.token_to_id("<pad>") != 0:
        raise ValueError("PRX tokenizer vocabulary must match the encoder")
    return raw
