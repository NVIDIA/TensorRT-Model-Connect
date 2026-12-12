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

    at_limit = "a" * 65_536
    command = [str(executable), str(tokenizer_path), at_limit, "1"]
    assert (
        json.loads(subprocess.check_output(command, text=True))
        == tokenizer.encode(at_limit).ids[:1]
    )

    for prompt, diagnostic in (
        (b"a" * 65_537, b"65536 UTF-8 bytes"),
        (b"a <mask>" + b"\xff", b"valid UTF-8"),
    ):
        command = [bytes(Path(executable)), bytes(Path(tokenizer_path)), prompt, b"1"]
        result = subprocess.run(command, capture_output=True, check=False)
        assert result.returncode == 9 and diagnostic in result.stderr
        for guidance in (b"guided", b"unguided"):
            negative = [
                bytes(Path(executable)),
                bytes(Path(tokenizer_path)),
                b"a",
                b"1",
                prompt,
                guidance,
            ]
            result = subprocess.run(negative, capture_output=True, check=False)
            assert result.returncode == 9 and diagnostic in result.stderr
