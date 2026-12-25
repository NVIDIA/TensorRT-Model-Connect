# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import subprocess
import pytest

from families.joy_echo.tests.test_e2e import checkpoint_directory


def test_native_caption_tokenizer_matches_published_gemma(tmp_path):
    runtime = os.environ.get("TRTMC_NATIVE_BUILD_DIR") or os.environ.get("TRTMC_RUNTIME_ROOT")
    if not runtime:
        pytest.skip("set TRTMC_NATIVE_BUILD_DIR or TRTMC_RUNTIME_ROOT")
    staging = tmp_path / "checkpoint"
    staging.mkdir()
    directory = checkpoint_directory(staging)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(Path(directory) / "gemma", local_files_only=True)
    samples = [
        "",
        "1 < 2 and 5 > 4",
        "What is the capital of France?",
        "Write a Python function returning the nth Fibonacci number.",
        "fooBar HTTPServer123 can't I've isn't",
        "  a\tB\n\nC\r\n   def(x):\n    return 12345",
        "!@#$%^&*()_+{}[]:/\n\n",
        "a   ",
        "A\n B",
        "9876543210",
        "print('Hello, World!')",
    ]
    source = tmp_path / "tokenizer.json"
    source.write_text(tokenizer.backend_tokenizer.to_str(), encoding="utf-8")
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            [
                {"text": text, "ids": tokenizer.encode(text, add_special_tokens=True)}
                for text in samples
            ]
        )
    )
    subprocess.run(
        [str(Path(runtime) / "families/joy_echo/test_joy_echo_tokenizer"), str(source), str(cases)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
