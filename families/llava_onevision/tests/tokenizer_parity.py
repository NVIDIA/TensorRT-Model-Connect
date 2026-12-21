# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent real-checkpoint BPE oracle for the native tokenizer."""

import json
import subprocess

STRINGS = (
    "",
    "What type of vehicle is shown?",
    "I'M sure they'll say it's fine; we'd've known.",
    "’Twas café or cafe\u0301? 東京タワー, Москва, مرحبا, ① ² Ⅻ ١٢٣",
    "\ufeffword\t\u0085spaces  and\n\nnewlines \r\n",
    "In 2025, 1,234.56 units cost $78.90 (≈ €72).",
    "emoji 🙂👍🏽 <image><video> and literal<|im_end|>",
    "<|im_start|>user <image>\nWhat type of vehicle is shown?<|im_end|><|im_start|>assistant\n",
)


def check_tokenizer(probe, tokenizer_path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    completed = subprocess.run(
        [probe, tokenizer_path], input=json.dumps(STRINGS), capture_output=True,
        encoding="utf-8", timeout=30, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    native = json.loads(completed.stdout)
    expected = []
    for text in STRINGS:
        ids = tokenizer.encode(text).ids
        expected.append({"ids": ids, "text": tokenizer.decode(ids)})
    assert native == expected
