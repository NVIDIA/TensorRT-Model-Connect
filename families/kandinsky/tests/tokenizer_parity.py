# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native token IDs, attention masks and XLM-R positions with HF tokenizers."""

import json
import subprocess
from pathlib import Path


PROMPTS = (
    "",
    "A studio photograph of a single shiny red apple on a white ceramic plate, plain blue background",
    "  Crème brûlée\tand\nmédium. Café e\u0301, Greek ΟΣ.  ",
    "红色苹果、日本語、한국어、العربية",
    "emoji 🐈‍👤 👍🏽 and １ 2 3",
    "extra <s> <pad> <mask> </s> and <|endoftext|>",
    "A <|ENDOFTEXT|> Cat! <|STARTOFTEXT|>",
    "A\vblue\u0085cat and a red\vapple",
    "word " * 600,
)


def compare_tokenizers(probe: Path, decoder: Path, prior: Path, tmp_path: Path) -> int:
    from families.kandinsky.tokenizer_assets import load_tokenizers

    decoder_ref, prior_ref = load_tokenizers(decoder, prior)
    prior_json = tmp_path / "prior-tokenizer.json"
    decoder_json = tmp_path / "decoder-tokenizer.json"
    prior_json.write_text(prior_ref.backend_tokenizer.to_str(), encoding="utf-8")
    decoder_json.write_text(decoder_ref.backend_tokenizer.to_str(), encoding="utf-8")
    completed = subprocess.run(
        [str(probe), str(prior_json), str(decoder_json)],
        input="".join(json.dumps(prompt) + "\n" for prompt in PROMPTS),
        text=True, capture_output=True, timeout=30, check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(completed.stderr)
    results = [json.loads(line) for line in completed.stdout.splitlines()]
    if len(results) != len(PROMPTS):
        raise AssertionError(f"Tokenizer probe returned {len(results)} rows for {len(PROMPTS)} prompts")
    for prompt, actual in zip(PROMPTS, results, strict=True):
        clip = prior_ref(prompt, max_length=77, padding="max_length", truncation=True)
        xlm = decoder_ref(prompt, max_length=77, padding="max_length", truncation=True)
        position = 1
        positions = []
        for token in xlm.input_ids:
            position += token != decoder_ref.pad_token_id
            positions.append(1 if token == decoder_ref.pad_token_id else position)
        expected = {
            "prior_ids": clip.input_ids,
            "prior_length": sum(clip.attention_mask),
            "prior_eos": clip.input_ids.index(prior_ref.eos_token_id),
            "decoder_ids": xlm.input_ids,
            "decoder_keep": xlm.attention_mask,
            "decoder_positions": positions,
        }
        for key, value in expected.items():
            if actual.get(key) != value:
                raise AssertionError((key, prompt[:80], str(actual.get(key))[:180], str(value)[:180]))
    return len(PROMPTS)
