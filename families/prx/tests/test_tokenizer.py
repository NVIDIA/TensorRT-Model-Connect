# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import subprocess

from tokenizers import Tokenizer


def assert_tokenization(executable, tokenizer_path):
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    for prompt in (
        "",
        "a red sailboat  at sunset",
        'a sign reading "OPEN"',
        "café 🌻 東京",
        "a <mask> on a table",
        "stones " * 300,
    ):
        ids = tokenizer.encode(prompt).ids[:256]
        command = [str(executable), str(Path(tokenizer_path)), prompt, "256"]
        actual = json.loads(subprocess.check_output(command, text=True))
        assert actual == ids, repr(prompt)
