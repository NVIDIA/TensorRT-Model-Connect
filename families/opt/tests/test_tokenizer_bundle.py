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
        "model": {"type": "BPE", "vocab": {"</s>": 2, "hello": 3}, "merges": ["h e", "he l"]},
    }).encode("utf-8")


def test_resolve_tokenizer_json_reads_existing_file(tmp_path):
    payload = _valid_bpe_payload()
    (tmp_path / "tokenizer.json").write_bytes(payload)
    assert _resolve_tokenizer_json(tmp_path) == payload


def test_resolve_tokenizer_json_rejects_malformed_file(tmp_path):
    (tmp_path / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {}}}))
    with pytest.raises(ValueError, match="model.merges"):
        _resolve_tokenizer_json(tmp_path)

    with pytest.raises(ValueError, match="not valid JSON"):
        _validate_tokenizer_json(b"{not-json", "test")


def test_resolve_tokenizer_json_synthesizes_when_missing(tmp_path, monkeypatch):
    payload = _valid_bpe_payload()
    seen = {}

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


def test_resolve_tokenizer_json_fails_fast_when_synthesis_unavailable(tmp_path, monkeypatch):
    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path, *, local_files_only=False, use_fast=False):
            raise OSError("missing vocab.json and merges.txt")

    import transformers

    monkeypatch.setattr(transformers, "AutoTokenizer", _FakeAutoTokenizer)
    with pytest.raises(ValueError, match="OPT bundle requires tokenizer.json"):
        _resolve_tokenizer_json(tmp_path)
