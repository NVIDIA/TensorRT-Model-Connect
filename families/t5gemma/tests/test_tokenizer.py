# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import subprocess

import pytest

from families.t5gemma.tokenizer import checked_tokenizer_bytes


@pytest.fixture
def token_json():
    tokens = ["a", "▁", "\t", *(f"<0x{byte:02X}>" for byte in range(256) if byte != 9)]
    vocab = {text: id_ for id_, text in enumerate(tokens)}
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithPrevious",
            "invert": False,
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {},
        },
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
            ],
        },
        "model": {
            "type": "BPE",
            "byte_fallback": True,
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }


def test_documented_tokenizer_profile(token_json, tmp_path):
    path = tmp_path / "tokenizer.json"
    data = json.dumps(token_json).encode()
    path.write_bytes(data)

    assert checked_tokenizer_bytes(path, len(token_json["model"]["vocab"])) == data


@pytest.mark.parametrize("bad_id", [0.0, 1, 2**32])
def test_bad_vocabulary_is_rejected_before_engine_build(token_json, tmp_path, bad_id):
    path = tmp_path / "tokenizer.json"
    vocab = token_json["model"]["vocab"]
    vocab["a"] = bad_id
    path.write_text(json.dumps(token_json), encoding="utf-8")

    with pytest.raises(ValueError, match="T5Gemma"):
        checked_tokenizer_bytes(path, len(vocab))


@pytest.mark.trt
@pytest.mark.parametrize("bad_id", [0.0, 2**32, 2**63])
def test_native_tokenizer_rejects_malformed_ids(token_json, tmp_path, bad_id):
    path = tmp_path / "tokenizer.json"
    vocab = token_json["model"]["vocab"]
    vocab["a"] = bad_id
    path.write_text(json.dumps(token_json), encoding="utf-8")
    binary = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]).resolve() / "test_t5gemma_tokenizer"

    result = subprocess.run(
        [str(binary), str(path), str(len(vocab))],
        input='["a"]',
        capture_output=True,
        encoding="utf-8",
        timeout=20,
    )

    assert result.returncode != 0
    assert "Invalid T5Gemma vocabulary ID" in result.stderr


def _duplicate_merges(token_json):
    model = token_json["model"]
    model["vocab"]["aa"] = len(model["vocab"])
    model["merges"] = [["a", "a"], ["a", "a"]]


def test_duplicate_merges_fail_builder_validation(token_json, tmp_path):
    _duplicate_merges(token_json)
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(token_json), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate T5Gemma BPE merge"):
        checked_tokenizer_bytes(path, len(token_json["model"]["vocab"]))


@pytest.mark.trt
@pytest.mark.parametrize(
    ("invalid_data", "message"),
    [("added_id", "Invalid T5Gemma vocabulary ID"), ("merge", "Duplicate T5Gemma BPE merge")],
)
def test_native_rejects_invalid_added_ids_and_merges(token_json, tmp_path, invalid_data, message):
    if invalid_data == "merge":
        _duplicate_merges(token_json)
    else:
        token_json["added_tokens"] = [
            {
                "id": 0.0,
                "content": "a",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            }
        ]
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(token_json), encoding="utf-8")
    binary = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]).resolve() / "test_t5gemma_tokenizer"

    result = subprocess.run(
        [str(binary), str(path), str(len(token_json["model"]["vocab"]))],
        input='["a"]',
        capture_output=True,
        encoding="utf-8",
        timeout=20,
    )

    assert result.returncode != 0
    assert message in result.stderr


def _run_tokenizer_profile(token_json, tmp_path, inputs, *, vocab_suffix=""):
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(token_json), encoding="utf-8")
    binary = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]).resolve() / "test_t5gemma_tokenizer"
    return subprocess.run(
        [str(binary), str(path), f"{len(token_json['model']['vocab'])}{vocab_suffix}"],
        input=json.dumps(inputs),
        capture_output=True,
        encoding="utf-8",
        timeout=20,
    )


@pytest.mark.trt
@pytest.mark.parametrize("field", ["added_tokens", "merges"])
def test_native_tokenizer_requires_rule_arrays(token_json, tmp_path, field):
    target = token_json if field == "added_tokens" else token_json["model"]
    target[field] = None
    result = _run_tokenizer_profile(token_json, tmp_path, ["a"])
    assert result.returncode != 0
    assert field in result.stderr


@pytest.mark.trt
def test_repeated_added_token_keeps_special_filtering(token_json, tmp_path):
    from tokenizers import Tokenizer

    token = {
        "id": 0,
        "content": "a",
        "single_word": False,
        "lstrip": False,
        "rstrip": False,
        "normalized": False,
        "special": True,
    }
    token_json["added_tokens"] = [token, {**token, "special": False}]
    result = _run_tokenizer_profile(token_json, tmp_path, [[0]])
    assert result.returncode == 0, result.stderr
    reference = Tokenizer.from_str(json.dumps(token_json))
    assert reference.decode([0]) == ""
    assert json.loads(result.stdout) == [{"ids": [0], "text": reference.decode([0])}]


@pytest.mark.trt
@pytest.mark.parametrize(
    ("inputs", "vocab_suffix", "message"),
    [
        (["a"], "junk", "vocabulary size"),
        ({"entry": "a"}, "", "input must be a JSON array"),
        ([[0.5]], "", "invalid token ID"),
        ([[2**32]], "", "invalid token ID"),
    ],
)
def test_native_consumer_rejects_malformed_arguments(
    token_json, tmp_path, inputs, vocab_suffix, message
):
    result = _run_tokenizer_profile(token_json, tmp_path, inputs, vocab_suffix=vocab_suffix)
    assert result.returncode != 0
    assert message in result.stderr
