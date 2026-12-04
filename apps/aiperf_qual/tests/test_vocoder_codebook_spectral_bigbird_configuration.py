# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification matrix executability tests for stage/pr2953."""

from pathlib import Path

from trtmc_aiperf_qual import matrix, selection
from trtmc_aiperf_qual.config import Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def test_wt_final_2953_profiles_are_executable():
    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    env = Environment({"repo": str(REPOSITORY)})
    expected = {
        "speecht5-hifigan": "families/speecht5_hifigan/reference/adapter.py",
        "mimi": "families/mimi/reference/adapter.py",
        "higgs-audio-v2-tokenizer": "families/higgs_audio_v2_tokenizer/reference/adapter.py",
        "w2v-bert-2.0": "families/wav2vec2_bert/reference/adapter.py",
        "bigbird-roberta-base": "families/big_bird/reference/adapter.py",
    }
    for profile, adapter in expected.items():
        assert profile in catalog and catalog[profile].excluded is None, profile
        entry = matrix.row(env, profile)
        assert entry["executable"], (profile, entry["problem"])
        assert entry["native_path"] == adapter
