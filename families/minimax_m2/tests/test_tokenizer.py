# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native ByteLevel decoding against the independent Rust tokenizer."""

import json
import os
from pathlib import Path
import subprocess

import pytest
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers


@pytest.mark.parametrize("piece", [" ", "a b", "λ", "你好", "Ġλ"])
def test_non_special_added_piece_uses_bytelevel_decoder_fallback(tmp_path, piece):
    reference = Tokenizer(models.BPE(vocab={"a": 0}, merges=[]))
    reference.normalizer = normalizers.NFC()
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"[\s\S]+"), behavior="removed", invert=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    reference.add_tokens([AddedToken(piece, normalized=False)])
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text(reference.to_str())
    token = reference.token_to_id(piece)
    requests = [[token], [0, token, 0]]
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(requests))
    binary = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_minimax_m2_tokenizer"
    completed = subprocess.run(
        [str(binary), str(tokenizer), str(path)], capture_output=True, text=True, check=True
    )
    actual = json.loads(completed.stdout)
    assert [item["decoded"] for item in actual] == [
        reference.decode(ids, skip_special_tokens=True) for ids in requests
    ]
