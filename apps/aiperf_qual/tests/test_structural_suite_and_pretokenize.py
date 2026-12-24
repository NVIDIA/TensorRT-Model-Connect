# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for reference-venv pretokenization fallback, build_settings fit_to_request sizing,
and NanoChat / OmniGen / Solar-Open profile contracts."""

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_qual import absolute
from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment(
        {"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)}
    )


def test_pretokenized_falls_back_to_reference_python_for_family_tokenizer_deps(
    monkeypatch, tmp_path: Path
) -> None:
    def _fail_local(_model):
        raise ValueError("missing rjieba in orchestrator venv")

    seen: list[tuple[list[str], int | None]] = []

    def _fake_ref(_model, prompts, effective, _env, tokenizer_class=None):
        seen.append((list(prompts), effective, tokenizer_class))
        return [[11, 22, 33] for _ in prompts]

    monkeypatch.setattr(absolute, "_candidate_tokenizer", _fail_local)
    monkeypatch.setattr(absolute, "_pretokenize_via_reference_python", _fake_ref)

    model = {
        "candidate": {"max_sequence_length": 128},
        "reference": {"requirements": "families/cpmant/requirements.txt"},
    }
    samples = [
        {"sample_id": "s0", "request": {"prompt": "hello", "max_new_tokens": 8}, "request_sha": "a"}
    ]
    out = absolute._pretokenized(
        model, samples, environment=_env(tmp_path), tokenizer_class="CpmAntTokenizer"
    )
    assert seen == [(["hello"], 128, "CpmAntTokenizer")]
    assert out[0]["request"] == {"token_ids": [11, 22, 33], "max_new_tokens": 8}
    assert out[0]["request_sha"] != "a"


def test_final_7_profile_contracts_resolve(tmp_path: Path) -> None:
    env = _env(tmp_path)

    nano = resolve_model("chinese-babylm-nanochat-d22-step10000", env)
    assert nano["reference"]["adapter"] == "families/nanochat/reference/adapter.py"

    omni = resolve_model("omnigen-v1-edit", env)
    assert omni["catalog_request"] == {"height": None, "width": None}

    solar = resolve_model("solar-open-100b", env)
    recs = solar["absolute"][0]["suite_definition"]["source"]["records"]
    assert all(1 <= int(r["request"]["max_new_tokens"]) <= 8 for r in recs)
