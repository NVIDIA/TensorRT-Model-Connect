# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import subprocess
import pytest

from families.mistral4.tests.test_e2e import checkpoint_directory


def test_native_instruction_tokenizer_matches_published_active_regex(tmp_path):
    native = os.environ.get("TRTMC_NATIVE_BUILD_DIR") or os.environ.get("TRTMC_RUNTIME_ROOT")
    if not native:
        pytest.skip("set TRTMC_NATIVE_BUILD_DIR or TRTMC_RUNTIME_ROOT")
    checker = Path(native) / "families/mistral4/test_mistral4_tokenizer"
    assert checker.is_file(), f"build test_mistral4_tokenizer under {native}"
    directory = checkpoint_directory()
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
    expectations = [
        {"text": text, "ids": tokenizer.encode(text, add_special_tokens=False)} for text in samples
    ]
    expectations.extend(
        {"ids": ids, "decoded": tokenizer.decode(ids, skip_special_tokens=True)}
        for ids in ([1195], [1195, 1169])
    )
    cases.write_text(json.dumps(expectations), encoding="utf-8")
    subprocess.run(
        [str(checker), str(source), str(cases)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
