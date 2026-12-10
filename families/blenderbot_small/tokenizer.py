# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Package the BlenderBot Small vocabulary and ranked character BPE rules."""

from pathlib import Path

from .config import Config, read_object


def tokenizer_config(directory: Path, config: Config) -> dict:
    vocab = read_object(directory / "vocab.json")
    if any(
        type(index) is not int or not 0 <= index < config.vocab_size for index in vocab.values()
    ):
        raise ValueError("BlenderBot Small vocabulary contains an invalid ID")
    if set(vocab.values()) != set(range(config.vocab_size)) or len(vocab) != config.vocab_size:
        raise ValueError("BlenderBot Small vocabulary is not a bijection")

    specials = {
        "__null__": config.pad_token_id,
        "__start__": config.bos_token_id,
        "__end__": config.eos_token_id,
        "__unk__": config.unk_token_id,
    }
    if any(vocab.get(token) != index for token, index in specials.items()):
        raise ValueError("BlenderBot Small special tokens disagree with config.json")
    token_settings = {
        "bos_token": "__start__",
        "eos_token": "__end__",
        "pad_token": "__null__",
        "unk_token": "__unk__",
    }
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        path = directory / name
        if path.is_file():
            settings = read_object(path)
            if any(settings.get(key, value) != value for key, value in token_settings.items()):
                raise ValueError(f"BlenderBot Small special tokens disagree with {name}")
            if settings.get("added_tokens_decoder") or settings.get("additional_special_tokens"):
                raise ValueError("BlenderBot Small does not support checkpoint-added tokens")

    raw = (directory / "merges.txt").read_text(encoding="utf-8").splitlines()
    if not raw or not raw[0].startswith("#version:"):
        raise ValueError("BlenderBot Small merges.txt is missing its version header")
    pairs = [line.split() for line in raw[1:]]
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError("Malformed BlenderBot Small BPE merge")
    return {"vocab": vocab, "merges": pairs, "unk_id": config.unk_token_id, "specials": specials}
