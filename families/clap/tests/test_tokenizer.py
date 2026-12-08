# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path
import subprocess

import pytest
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers


@pytest.fixture(scope="module")
def tokenizer_binary():
    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--parallel", "2", "--target", "test_clap_tokenizer"],
        check=True,
        timeout=600,
    )
    return build_dir / "test_clap_tokenizer"


@pytest.mark.parametrize("include_marker", [False, True])
def test_native_bytelevel_whitespace_matches_reference(tmp_path, tokenizer_binary, include_marker):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    if include_marker:
        alphabet.append("▁")
    reference = Tokenizer(
        models.BPE(vocab={token: i for i, token in enumerate(alphabet)}, merges=[])
    )
    reference.normalizer = normalizers.Replace(Regex(r"\s+"), " ")
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer_path = tmp_path / "tokenizer.json"
    reference.save(str(tokenizer_path))

    expected = reference.encode("a b").ids
    for text in ("a b", "a  b", "a\u2003\u2003b"):
        result = subprocess.run(
            [str(tokenizer_binary), str(tokenizer_path), text],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert reference.encode(text).ids == expected
        assert json.loads(result.stdout) == expected
