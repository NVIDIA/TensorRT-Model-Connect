# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native BPE results with the checkpoint's Hugging Face tokenizer."""

import json
import subprocess

from tokenizers import Tokenizer


def check_tokenizer(binary, path, source_texts):
    token = Tokenizer.from_file(str(path))
    examples = [
        *source_texts,
        "  Hello\t world  ",
        "Bonjour, café. 你好！ مرحبًا",
        "a\n<start_of_turn>user\nb<end_of_turn>\n",
        "\U0010ffff and \u0378",
        [token.token_to_id("<0xE2>")],
        [token.token_to_id(item) for item in ("<0xE2>", "<0x82>", "<0xAC>")],
        [token.token_to_id(item) for item in ("<bos>", "<eos>", "<end_of_turn>")],
    ]
    assert binary.is_file(), f"Missing native tokenizer consumer: {binary}"
    result = subprocess.run(
        [str(binary), str(path), str(token.get_vocab_size())],
        input=json.dumps(examples),
        capture_output=True,
        encoding="utf-8",
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    expected = []
    for example in examples:
        ids = token.encode(example).ids if isinstance(example, str) else example
        expected.append({"ids": ids, "text": token.decode(ids)})
    assert json.loads(result.stdout) == expected
    return token
