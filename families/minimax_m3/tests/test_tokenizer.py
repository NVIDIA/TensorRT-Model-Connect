# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native tokenizer validation and ByteLevel parity with the Rust tokenizer."""

import json
import os
from pathlib import Path
import subprocess

import pytest
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers


@pytest.fixture(scope="module")
def tokenizer_binary():
    build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    subprocess.run(
        [
            "cmake",
            "--build",
            str(build),
            "--parallel",
            "2",
            "--target",
            "test_minimax_m3_tokenizer",
        ],
        check=True,
        timeout=600,
    )
    binary = build / "test_minimax_m3_tokenizer"
    assert binary.is_file(), "native tokenizer consumer was not built"
    return binary


@pytest.fixture
def reference_tokenizer():
    reference = Tokenizer(models.BPE(vocab={"a": 0}, merges=[]))
    reference.normalizer = normalizers.NFC()
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"[\s\S]+"), behavior="removed", invert=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    return reference


@pytest.mark.parametrize("piece", [" ", "a b", "λ", "你好", "Ġλ"])
def test_non_special_added_piece_uses_bytelevel_decoder_fallback(
    tmp_path, piece, tokenizer_binary, reference_tokenizer
):
    reference = reference_tokenizer
    reference.add_tokens([AddedToken(piece, normalized=False)])
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text(reference.to_str())
    token = reference.token_to_id(piece)
    requests = [[token], [0, token, 0]]
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(requests))
    completed = subprocess.run(
        [str(tokenizer_binary), str(tokenizer), str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    actual = json.loads(completed.stdout)
    assert [item["decoded"] for item in actual] == [
        reference.decode(ids, skip_special_tokens=True) for ids in requests
    ]


def test_rejects_empty_added_token_at_load(tmp_path, tokenizer_binary, reference_tokenizer):
    reference_tokenizer.add_tokens([AddedToken("added", normalized=False)])
    config = json.loads(reference_tokenizer.to_str())
    config["added_tokens"][0]["content"] = ""
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text(json.dumps(config))
    # No encode request is sent. The malformed tokenizer must fail construction.
    requests = tmp_path / "requests.json"
    requests.write_text("[]")
    completed = subprocess.run(
        [str(tokenizer_binary), str(tokenizer), str(requests)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert completed.returncode == 1
    assert "empty MiniMax added-token content" in completed.stderr


@pytest.mark.parametrize(
    ("text", "budget", "fits"),
    [
        ("aaaa", 2, True),
        ("aaaaa", 2, False),
        ("aaaaa<extra>", 4, True),
        ("aaaaa<extra>", 3, False),
        ("e\u0301", 1, True),
        ("a" * 8192, 1, False),
    ],
)
def test_prefix_budget(tmp_path, tokenizer_binary, reference_tokenizer, text, budget, fits):
    reference = reference_tokenizer
    reference.model = models.BPE(
        vocab={"a": 0, "aa": 1, "Ã": 2, "©": 3, "Ã©": 4},
        merges=[("a", "a"), ("Ã", "©")],
    )
    reference.add_tokens([AddedToken("<extra>", normalized=False)])
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text(reference.to_str())
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([text]))
    expected = reference.encode(text).ids
    assert (len(expected) <= budget) == fits

    completed = subprocess.run(
        [str(tokenizer_binary), str(tokenizer_path), str(requests), str(budget)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if fits:
        completed.check_returncode()
        assert json.loads(completed.stdout)[0]["ids"] == expected
    else:
        assert completed.returncode == 1
        assert "prefix and requested output must fit bundle capacity" in completed.stderr
