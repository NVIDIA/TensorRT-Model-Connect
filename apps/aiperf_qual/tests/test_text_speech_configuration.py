# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family configuration and parity coverage tests."""

from pathlib import Path

from trtmc_aiperf_qual import absolute
from trtmc_aiperf_qual.config import Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def test_text_translation_head_scores_and_tts_profiles_are_selected_and_executable():
    from trtmc_aiperf_qual import matrix, models, selection

    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    env = Environment({"repo": str(REPOSITORY)})
    expected = {
        "seamless-m4t-v2-large-text": "families/seamless_m4t_v2/reference/adapter.py",
        "seamless-m4t-v2-large-text-fp32": "families/seamless_m4t_v2/reference/adapter.py",
        "seamless-m4t-v2-large-text-fp8": "families/seamless_m4t_v2/reference/adapter.py",
        "openmed-chemicaldetect-euromed": "families/eurobert/reference/adapter.py",
        "privacy-filter-nemotron-v2": "families/openai_privacy_filter/reference/adapter.py",
        "privacy-filter-nemotron-v2-fp16": "families/openai_privacy_filter/reference/adapter.py",
        "phonon-31m-en-fp32": "families/phonon/reference/adapter.py",
        "vibevoice-1.5b": "families/vibevoice/reference/adapter.py",
        "vibevoice-1.5b-fp32": "families/vibevoice/reference/adapter.py",
    }
    for profile, adapter in expected.items():
        assert catalog[profile].excluded is None, (profile, catalog[profile].excluded)
        entry = matrix.row(env, profile)
        assert entry["executable"], (profile, entry["problem"])
        assert entry["native_path"] == adapter

    seamless_fp8 = models.resolve_model("seamless-m4t-v2-large-text-fp8", env)
    assert seamless_fp8["reference"]["requirements"] == "families/seamless_m4t_v2/requirements.txt"
    assert seamless_fp8["absolute"][0]["suite"] == "flores200-en-fr-translation"

    vibe_bf16 = models.resolve_model("vibevoice-1.5b", env)
    assert vibe_bf16["reference"]["requirements"] == "families/vibevoice/requirements.txt"
    assert vibe_bf16["supplementary"][0]["suite"] == "seedtts-en-200-plain"


def test_fit_prompt_counts_source_text_for_translation_requests(monkeypatch):
    class WordTokenizer:
        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": list(range(len(text.split()) + (2 if add_special_tokens else 0)))}

    import transformers
    monkeypatch.setattr(absolute, "tokenizer_source", lambda model: ("tok", None))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: WordTokenizer())
    samples = [
        {"sample_id": "short", "request": {"source_text": "hello world", "max_new_tokens": 64}},
        {"sample_id": "too-long", "request": {"source_text": " ".join(["w"] * 120), "max_new_tokens": 64}},
    ]
    kept = absolute._fitted({"candidate": {"max_sequence_length": 64}, "reference": {}}, samples, min_new=16)
    assert [s["sample_id"] for s in kept] == ["short"]
    assert kept[0]["request"]["max_new_tokens"] == 52
