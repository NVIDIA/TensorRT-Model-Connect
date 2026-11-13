# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import subprocess
import pytest


def test_native_instruction_tokenizer_matches_published_active_regex(tmp_path):
    directory = os.environ.get("TRTMC_MISTRAL4_MODEL_DIR")
    runtime = os.environ.get("TRTMC_RUNTIME_ROOT")
    if not directory or not runtime:
        pytest.skip("requires the checkpoint and native tokenizer checker")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, fix_mistral_regex=True
    )
    samples = [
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
    source.write_text(tokenizer.backend_tokenizer.to_str())
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            [
                {"text": text, "ids": tokenizer.encode(text, add_special_tokens=False)}
                for text in samples
            ]
        )
    )
    subprocess.run(
        [str(Path(runtime) / "families/mistral4/test_mistral4_tokenizer"), str(source), str(cases)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
