# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native Video-LLaVA tokenizer against Hugging Face tokenizers."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

STRINGS = (
    "",
    "Hello world",
    " Hello world",
    "  Hello",
    "\nHello",
    "\u2581Hello",
    " \u2581Hello",
    "USER: <image>\nWhat type of vehicle is shown? Answer with one word. ASSISTANT:",
    "USER: <video>\nWhat color is the moving square? Answer with one word. ASSISTANT:",
    "USER: <image><video>\nCompare the image and video. ASSISTANT:",
    "USER: <image> <video> Compare them. ASSISTANT:",
    "<image><image>hi",
    "<image> Hello",
    "<video>Why is this video funny? ASSISTANT:",
    "a<image>b",
    "a <image> b",
    "a  b",
    "   ",
    "日本語 emoji \U0001f680 café naïve résumé",
    "<s><unk></s><pad><image><video>",
)


def check_tokenizer(probe: Path, tokenizer_json: Path, *, check_all_single_ids: bool = False) -> None:
    from tokenizers import Tokenizer

    oracle = Tokenizer.from_file(str(tokenizer_json))
    decode_ids = [[i] for i in range(oracle.get_vocab_size())] if check_all_single_ids else []
    with tempfile.TemporaryDirectory() as tmp:
        inputs_path = Path(tmp) / "inputs.json"
        inputs_path.write_text(
            json.dumps({"texts": list(STRINGS), "decode_ids": decode_ids}, ensure_ascii=False),
            encoding="utf-8",
        )
        completed = subprocess.run(
            [str(probe), str(tokenizer_json), str(inputs_path)],
            capture_output=True,
            encoding="utf-8",
            timeout=120,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        actual = json.loads(completed.stdout)

    assert len(actual["encoded"]) == len(STRINGS)
    for text, row in zip(STRINGS, actual["encoded"]):
        expected_ids = oracle.encode(text).ids
        expected_text = oracle.decode(expected_ids, skip_special_tokens=True)
        assert row["ids"] == expected_ids, (text, row["ids"], expected_ids)
        assert row["text"] == expected_text, (text, row["text"], expected_text)

    if decode_ids:
        assert len(actual["decoded"]) == len(decode_ids)
        for id_list, text in zip(decode_ids, actual["decoded"]):
            expected = oracle.decode(id_list, skip_special_tokens=True)
            assert text == expected, (id_list, text, expected)
