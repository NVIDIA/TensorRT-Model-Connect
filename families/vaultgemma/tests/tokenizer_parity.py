# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check native BPE and decoding against the pinned Hugging Face tokenizer."""

import json
import subprocess

from families.vaultgemma.config import read_config, read_json
from families.vaultgemma.tokenizer import export_tokenizer


def check_tokenizer(probe, checkpoint, tmp_path, prompt):
    from transformers import GemmaTokenizer

    reference = GemmaTokenizer.from_pretrained(
        checkpoint, trust_remote_code=False, local_files_only=True
    )
    config = read_config(read_json(checkpoint / "config.json"), None)
    table = tmp_path / "vaultgemma-tokenizer.json"
    table.write_text(
        json.dumps(export_tokenizer(checkpoint, config), ensure_ascii=False), encoding="utf-8"
    )
    prefixes = [
        prompt,
        "",
        "Hello, World  😀",
        "é e\u0301  \t🤔",
        "<bos>x<eos>",
        "Hello <mask>  world",
        "🍄👩‍💻",
        " 😀\U0010ffffä",
        " \t \n ",
        "▁",
        "<0x01>",
        "a\x00b",
        "<start_of_image><ctrl1>\t\tあ",
        "中文 العربية Cyrillic: Москва",
        "a" + " " * 256 + "b",
    ]
    groups = (
        [0xF0, 0x9F, 0x8D, 0x84],
        [0xF0, 0xFF, 0x8D, 0x84],
        [0x41, 0xFF, 0x42],
    )
    byte_ids = [
        [reference.convert_tokens_to_ids(f"<0x{value:02X}>") for value in group] for group in groups
    ]
    single_ids = [[value] for value in range(config.vocab)]
    inputs = prefixes + byte_ids + single_ids
    run = subprocess.run(
        [str(probe), str(table), str(config.vocab), str(config.bos)],
        input=json.dumps(inputs),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    results = json.loads(run.stdout)
    expected_prefixes = reference(prefixes)["input_ids"]
    native_prefixes = [result["ids"] for result in results[: len(prefixes)]]
    assert native_prefixes == expected_prefixes
    native_text = [result["text"] for result in results]
    expected_text = reference.batch_decode(
        expected_prefixes + byte_ids + single_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    assert native_text == expected_text
    return len(prefixes), len(byte_ids), len(single_ids)
