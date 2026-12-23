# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import pytest

from trtmc_aiperf_qual import absolute
from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]

_PRETOKENIZED_PROFILES = (
    "bigbird-pegasus-arxiv-short-encoder",
    "diffllama-handcut-token-features",
    "ettin-decoder-150m",
    "gpt-neox-japanese-2.7b-features",
    "markuplm-base-default-xpath",
    "mvp",
    "rembert",
    "splinter-base",
)

_TRUST_REMOTE_CODE_PROFILES = {
    "chinese-babylm-nanochat-d22-step10000": None,
    "hyperclovax-seed-think-14b": "families/hyperclovax/requirements.txt",
    "llada2.1-mini": "families/llada2_moe/requirements.txt",
    "minicpm3-4b": "families/minicpm3/tests/requirements.txt",
    "vela3-fast-backbone": None,
}


def _env(tmp_path: Path) -> Environment:
    return Environment(
        {"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)}
    )


def test_pretokenized_replaces_prompt_with_clamped_token_ids_and_updates_sha(monkeypatch):
    seen_calls: list[dict] = []

    def fake_tokenizer(text: str, **kwargs):
        seen_calls.append({"text": text, **kwargs})
        max_len = kwargs.get("max_length")
        ids = [101, 200, 300, 400, 500, 102]
        return {"input_ids": ids[:max_len] if max_len else ids}

    monkeypatch.setattr(absolute, "_candidate_tokenizer", lambda model: fake_tokenizer)
    model = {"candidate": {"max_sequence_length": 4}}
    samples = [{"sample_id": "s0", "request": {"prompt": "hello world"}, "request_sha": "old"}]

    out = absolute._pretokenized(model, samples, limit=256)
    assert out[0]["request"] == {"token_ids": [101, 200, 300, 400]}
    assert out[0]["request_sha"] != "old"
    assert seen_calls == [
        {"text": "hello world", "add_special_tokens": True, "truncation": True, "max_length": 4}
    ]

    # Rejects empty tokenization explicitly rather than silently emitting empty token_ids.
    monkeypatch.setattr(
        absolute, "_candidate_tokenizer", lambda model: lambda text, **k: {"input_ids": []}
    )
    with pytest.raises(ValueError, match="empty token_ids"):
        absolute._pretokenized(model, samples, limit=4)


def test_pretokenized_and_remote_code_profiles_resolve_contracts(tmp_path):
    env = _env(tmp_path)

    for prof in _PRETOKENIZED_PROFILES:
        resolved = resolve_model(prof, env)
        assert resolved["absolute"][0]["pretokenize"] is True

    for prof, expected_req in _TRUST_REMOTE_CODE_PROFILES.items():
        resolved = resolve_model(prof, env)
        ref = resolved["reference"]
        assert ref["trust_remote_code"] is True
        assert ref.get("requirements") == expected_req
        if expected_req:
            assert (REPO / expected_req).is_file()

    for prof in ("neomme-260m-bf16", "neomme-260m-fp16"):
        assert (
            resolve_model(prof, env)["reference"]["requirements"]
            == "families/neomme/requirements.txt"
        )

    for llava in ("llava-next-mistral-7b", "llava-next-mistral-7b-fp8"):
        assert resolve_model(llava, env)["absolute"][0]["suite_definition"]["request"] == {
            "max_new_tokens": 32,
            "do_sample": False,
        }

    qwen_audio = resolve_model("qwen2-audio-7b-instruct", env)["absolute"][0]["suite_definition"][
        "request"
    ]
    assert qwen_audio == {
        "prompt": "Transcribe the spoken English in this audio. Output only the transcription.",
        "max_new_tokens": 128,
    }
    assert resolve_model("sew-d-tiny-100k-ft-ls100h", env)["absolute"][0]["suite_definition"][
        "request"
    ] == {
        "language": "en",
    }
    got = resolve_model("got-ocr-2.0-hf-fp32", env)["absolute"][0]
    assert got["suite"] == "ocrbench-text"
    assert got["suite_definition"]["request"] == {
        "prompt": "",
        "max_new_tokens": 128,
        "temperature": 0.0,
    }


def test_family_adapter_and_granite_swa_profiles_resolve_contracts(tmp_path):
    env = _env(tmp_path)

    for prof in ("mgp-str-base", "mgp-str-base-bf16", "mgp-str-base-fp16"):
        m = resolve_model(prof, env)
        assert m["reference"]["adapter"] == "families/mgp_str/reference/adapter.py"
        assert m["absolute"][0]["suite"] == "ocrbench-text"
        assert m["absolute"][0]["suite_definition"]["request"] == {"prompt": ""}

    eomt = resolve_model("eomt-dinov3-ade-semantic-large-512", env)
    assert eomt["reference"]["adapter"] == "families/eomt/reference/adapter.py"
    assert eomt["reference"]["requirements"] == "families/eomt/requirements.txt"

    for prof, req_path in (
        ("granite-swash-2b-features", "families/granite_swa/requirements.txt"),
        ("granite-swash-moe-3b-features", "families/granitemoe_swa/requirements.txt"),
    ):
        m = resolve_model(prof, env)
        assert m["reference"]["requirements"] == req_path
        assert m["absolute"][0]["pretokenize"] is True
