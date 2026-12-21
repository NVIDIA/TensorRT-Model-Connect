# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-time tokenizer.json resolution and synthesis tests for the OPT family."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from families.opt.model import _resolve_tokenizer_json, _validate_tokenizer_json


def _valid_bpe_payload() -> bytes:
    return json.dumps({
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": {"</s>": 0, "h": 1, "e": 2, "l": 3, "o": 4, "he": 5, "hel": 6, "hell": 7, "hello": 8},
            "merges": ["h e", ["he", "l"], "hel l", "hell o"],
        },
    }).encode("utf-8")


def test_resolve_tokenizer_json_reads_existing_file(tmp_path):
    payload = _valid_bpe_payload()
    (tmp_path / "tokenizer.json").write_bytes(payload)
    assert _resolve_tokenizer_json(tmp_path) == payload


def test_resolve_tokenizer_json_rejects_malformed_or_empty_file(tmp_path):
    (tmp_path / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {}}}))
    with pytest.raises(ValueError, match="model.merges"):
        _resolve_tokenizer_json(tmp_path)

    with pytest.raises(ValueError, match="non-empty model.vocab"):
        _validate_tokenizer_json(json.dumps({"model": {"vocab": {}, "merges": []}}).encode("utf-8"), "empty")

    with pytest.raises(ValueError, match="non-empty model.vocab"):
        _validate_tokenizer_json(json.dumps({"model": {"vocab": {"a": True}, "merges": ["a b"]}}).encode("utf-8"), "bad-id")

    # Sparse IDs (>= len(vocab)) and duplicate IDs are discarded/corrupted by the native C++ BPE tokenizer.
    with pytest.raises(ValueError, match="unique, dense model.vocab IDs"):
        _validate_tokenizer_json(
            json.dumps({"model": {"vocab": {"</s>": 2, "hello": 3}, "merges": ["h e"]}}).encode("utf-8"),
            "sparse",
        )
    with pytest.raises(ValueError, match="unique, dense model.vocab IDs"):
        _validate_tokenizer_json(
            json.dumps({"model": {"vocab": {"a": 0, "b": 0}, "merges": ["a b"]}}).encode("utf-8"),
            "duplicate",
        )

    # Merge-free BPE tokenizers (merges: []) are valid in both Hugging Face tokenizers and the native OPT parser.
    empty_merges = json.dumps({"model": {"vocab": {"</s>": 0, "h": 1, "e": 2, "l": 3, "o": 4}, "merges": []}}).encode("utf-8")
    assert _validate_tokenizer_json(empty_merges, "empty-merges") == empty_merges

    for bad_merge in (["h", 3], ["only_one"], ["a", ""], "nospace", " leadingspace", "trailingspace ", 42):
        with pytest.raises(ValueError, match="malformed merge"):
            _validate_tokenizer_json(
                json.dumps({"model": {"vocab": {"h": 0, "e": 1}, "merges": [bad_merge]}}).encode("utf-8"),
                "bad-merge",
            )

    with pytest.raises(ValueError, match="not valid JSON"):
        _validate_tokenizer_json(b"{not-json", "test")

    # Sol R2 P2-7: Validate fields whose types the C++ BpeTokenizer loader enforces strictly.
    base_model = {"vocab": {"</s>": 0, "h": 1}, "merges": []}
    for bad_payload, match in (
        ({"model": {**base_model, "byte_fallback": "true"}}, "byte_fallback"),
        ({"model": base_model, "added_tokens": [{"content": "</s>", "id": "0"}]}, "added_tokens"),
        ({"model": base_model, "added_tokens": [{"content": "</s>", "id": 0, "special": "yes"}]}, "special"),
        ({"model": base_model, "pre_tokenizer": {"type": "Whitespace"}}, "unsupported pre_tokenizer"),
        (
            {"model": base_model, "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Whitespace"}]}},
            "unsupported pre_tokenizer",
        ),
        ({"model": base_model, "post_processor": {"type": "RobertaProcessing", "cls": ["<s>", "0"]}}, "RobertaProcessing"),
        ({"model": base_model, "decoder": {"type": "Sequence", "decoders": [{"type": "Strip", "start": "1"}]}}, "Strip start"),
    ):
        with pytest.raises(ValueError, match=match):
            _validate_tokenizer_json(json.dumps(bad_payload).encode("utf-8"), "strict-type")

    valid_with_extras = json.dumps({
        "model": {**base_model, "byte_fallback": True},
        "added_tokens": [{"content": "</s>", "id": 0, "special": True}],
        "pre_tokenizer": {"type": "ByteLevel"},
        "post_processor": {"type": "ByteLevel"},
        "decoder": {"type": "ByteLevel"},
    }).encode("utf-8")
    assert _validate_tokenizer_json(valid_with_extras, "valid-extras") == valid_with_extras


def test_resolve_tokenizer_json_synthesizes_when_missing(tmp_path, monkeypatch):
    payload = _valid_bpe_payload()
    seen = {}
    (tmp_path / "vocab.json").write_text(json.dumps({"</s>": 2, "hello": 3}), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\nh e\nhe l\n", encoding="utf-8")

    class _FakeBackend:
        def to_str(self) -> str:
            return payload.decode("utf-8")

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path, *, local_files_only=False, use_fast=False):
            seen["args"] = (path, local_files_only, use_fast)
            return SimpleNamespace(backend_tokenizer=_FakeBackend())

    import transformers

    monkeypatch.setattr(transformers, "AutoTokenizer", _FakeAutoTokenizer)
    resolved = _resolve_tokenizer_json(tmp_path)
    assert resolved == payload
    assert seen["args"] == (str(tmp_path), True, True)


def test_resolve_tokenizer_json_fails_fast_when_assets_missing_or_synthesis_fails(tmp_path, monkeypatch):
    # Real OPT config without vocab.json/merges.txt must fail fast instead of synthesizing an empty vocab.
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "opt"}), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "GPT2Tokenizer"}), encoding="utf-8")
    with pytest.raises(ValueError, match="vocab.json"):
        _resolve_tokenizer_json(tmp_path)

    (tmp_path / "vocab.json").write_text(json.dumps({"</s>": 2}), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path, *, local_files_only=False, use_fast=False):
            raise OSError("corrupt vocab.json")

    import transformers

    monkeypatch.setattr(transformers, "AutoTokenizer", _FakeAutoTokenizer)
    with pytest.raises(ValueError, match="OPT bundle requires tokenizer.json"):
        _resolve_tokenizer_json(tmp_path)


def test_resolve_tokenizer_json_real_local_bpe_synthesis(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "opt"}), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "GPT2Tokenizer", "bos_token": "</s>", "eos_token": "</s>", "unk_token": "</s>"}),
        encoding="utf-8",
    )
    (tmp_path / "vocab.json").write_text(
        json.dumps({"</s>": 0, "h": 1, "e": 2, "l": 3, "o": 4, "he": 5, "hel": 6, "hell": 7, "hello": 8}),
        encoding="utf-8",
    )
    (tmp_path / "merges.txt").write_text("#version: 0.2\nh e\nhe l\nhel l\nhell o\n", encoding="utf-8")
    payload = _resolve_tokenizer_json(tmp_path)
    parsed = json.loads(payload)
    assert parsed["model"]["vocab"]["hello"] == 8
    assert len(parsed["model"]["merges"]) >= 1
