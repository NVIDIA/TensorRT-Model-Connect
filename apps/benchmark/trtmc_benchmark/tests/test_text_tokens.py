# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from trtmc_benchmark import text_tokens
from trtmc_benchmark.catalog import ManifestCatalog, resolve_case
from trtmc_benchmark.types import BenchmarkError

MASK, PAD, SPACE, UNK = 4, 0, 9, 3


class FakeTokenizer:
    """One ID per character: "_" is the mask, " " a lone word-boundary piece."""

    mask_token_id, pad_token_id, unk_token_id = MASK, PAD, UNK

    def __call__(self, text, pair=None, **kwargs):
        def ids(value):
            return [MASK if c == "_" else SPACE if c == " " else 10 + ord(c) % 50 for c in value]

        first = [1, *ids(text), 2]
        second = [*ids(pair), 2] if pair is not None else []
        return {
            "input_ids": first + second,
            "attention_mask": [1] * (len(first) + len(second)),
            "token_type_ids": [0] * len(first) + [1] * len(second),
        }

    def convert_tokens_to_ids(self, token):
        return SPACE if token == "▁" else UNK


@pytest.fixture
def fake_tokenizer(monkeypatch):
    calls = []

    def load(model):
        calls.append((model.hf_id, model.hf_revision))
        return FakeTokenizer()

    monkeypatch.setattr(text_tokens, "_tokenizer", load)
    return calls


def descriptor(tmp_path, task, *testcases):
    manifest = tmp_path / "families/example/tests/manifests/example.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "name": "example", "hf_id": "example/checkpoint", "hf_revision": "abc",
        "bundle": "example.bundle", "family": "example", "task": task, "precision": "fp32",
        "testcases": list(testcases),
    }))
    return ManifestCatalog(tmp_path / "families").resolve(str(manifest))


def test_prompt_becomes_checkpoint_token_ids(tmp_path, fake_tokenizer):
    model = descriptor(tmp_path, "masked_text_to_token_scores",
                       {"name": "case", "prompt": "ab_", "inputs": {"tokenize": True}})
    case = resolve_case(model, tmp_path / "example.bundle", case_name="case")
    assert case.request == {"token_ids": [1, 57, 58, MASK, 2]}
    assert case.sources["token_ids"] == "checkpoint tokenizer"
    assert fake_tokenizer == [("example/checkpoint", "abc")]


def test_first_e2e_prompt_and_generation_controls(tmp_path, fake_tokenizer):
    model = descriptor(tmp_path, "text_continuation", {
        "name": "case", "prompts": ["ab", "cd"], "max_new_tokens": 4, "inputs": {"tokenize": {}},
    })
    request = resolve_case(model, tmp_path / "example.bundle", case_name="case").request
    assert request == {"token_ids": [1, 57, 58, 2], "max_new_tokens": 4}


def test_repeated_text_pair_padded_to_length_with_mask_positions(tmp_path, fake_tokenizer):
    spec = {
        "text": [{"text": "a", "repeat": 3}, " _"],
        "text_pair": "b",
        "length": 12,
        "drop_space_before_mask": True,
        "outputs": ["token_ids", "attention_mask", "segment_ids", "prediction_positions"],
    }
    model = descriptor(tmp_path, "text_prediction_positions_to_token_scores",
                       {"name": "case", "prompt": "b", "inputs": {"tokenize": spec}})
    request = resolve_case(model, tmp_path / "example.bundle", case_name="case").request
    assert request == {
        "token_ids": [1, 57, 57, 57, MASK, 2, 58, 2, PAD, PAD, PAD, PAD],
        "attention_mask": [1] * 8 + [0] * 4,
        "segment_ids": [0] * 6 + [1, 1] + [0] * 4,
        "prediction_positions": [4],
    }


def test_long_text_is_truncated_to_its_first_tokens(tmp_path, fake_tokenizer):
    model = descriptor(tmp_path, "text_to_token_features",
                       {"name": "case", "inputs": {"tokenize": {"text": "abcdef", "truncate": 4}}})
    request = resolve_case(model, tmp_path / "example.bundle", case_name="case").request
    assert request == {"token_ids": [1, 57, 58, 59]}


def test_explicit_token_ids_still_select_with_input(tmp_path, fake_tokenizer):
    model = descriptor(tmp_path, "text_continuation",
                       {"name": "case", "prompt": "ab", "input": "token_ids", "token_ids": [5, 6]})
    assert resolve_case(model, tmp_path / "example.bundle", case_name="case").request == {
        "token_ids": [5, 6]
    }
    assert fake_tokenizer == []


@pytest.mark.parametrize(("case", "message"), [
    ({"prompt": "ab", "inputs": {"tokenize": {"length": 2}}}, "more than length 2"),
    ({"prompt": "ab", "inputs": {"tokenize": {"lenght": 9}}}, "unknown fields: lenght"),
    ({"prompt": "ab", "inputs": {"tokenize": {"outputs": ["ids"]}}}, "outputs must list"),
    ({"prompt": "ab", "inputs": {"tokenize": True, "token_ids": [1]}}, "remove the explicit token_ids"),
    ({"prompt": "ab", "input": "text", "inputs": {"tokenize": True}}, 'conflicts with "input"'),
    ({"prompt": "ab", "inputs": {"tokenize": {"outputs": ["prediction_positions"]}}}, "no mask token"),
    ({"inputs": {"tokenize": {"text": [{"text": "a", "repeat": -1}]}}}, "count >= 0"),
    ({"inputs": {"tokenize": "yes"}}, "true or an object"),
    ({"prompt": "ab", "inputs": {"tokenize": {"truncate": 0}}}, "truncate must be a positive integer"),
])
def test_invalid_specs(tmp_path, fake_tokenizer, case, message):
    model = descriptor(tmp_path, "text_continuation", {"name": "case", **case})
    with pytest.raises(BenchmarkError, match=message):
        resolve_case(model, tmp_path / "example.bundle", case_name="case")


def test_missing_tokenizer_skips_the_case_with_a_reason(tmp_path, monkeypatch):
    def unavailable(hf_id, revision):
        raise BenchmarkError(f"checkpoint tokenizer of {hf_id}@{revision} is not available locally")

    monkeypatch.setattr(text_tokens, "_load_tokenizer", unavailable)
    model = descriptor(tmp_path, "text_continuation",
                       {"name": "case", "prompt": "ab", "inputs": {"tokenize": True}})
    with pytest.raises(BenchmarkError, match="not available locally"):
        resolve_case(model, tmp_path / "example.bundle", case_name="case")
    listed = resolve_case(model, tmp_path / "example.bundle", case_name="case", bundle_only=True)
    assert "not available locally" in listed.request_error


def test_loader_reports_a_missing_local_checkpoint(monkeypatch):
    transformers = pytest.importorskip("transformers")

    def missing(*args, **kwargs):
        raise OSError("no local files")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", missing)
    text_tokens._load_tokenizer.cache_clear()
    with pytest.raises(BenchmarkError, match="example/none@rev is not available locally: OSError"):
        text_tokens._load_tokenizer("example/none", "rev")


def test_masked_positions_accept_no_blocked_attention(tmp_path):
    from trtmc_benchmark.task_adapters import resolve_task_case

    inputs = {"token_ids": [1, 2], "attention_mask": [1, 1], "segment_ids": [0, 0],
              "prediction_positions": [1], "blocked_attention": "none"}
    request = resolve_task_case(
        "text_prediction_positions_to_token_scores", {"inputs": inputs}, tmp_path
    ).request
    assert request == inputs
