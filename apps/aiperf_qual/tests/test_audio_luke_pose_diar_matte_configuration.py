# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification matrix executability tests for stage/pr2950."""

from pathlib import Path

from trtmc_aiperf_qual import matrix, selection
from trtmc_aiperf_qual.config import Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def test_wt_final_2950_profiles_are_executable():
    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    env = Environment({"repo": str(REPOSITORY)})
    expected = {
        "qwen2-audio-7b-instruct": "families/qwen2_audio/reference/adapter.py",
        "luke-large-finetuned-tacred": "families/luke/reference/adapter.py",
        "vitpose-base-simple": "families/vitpose/reference/adapter.py",
        "nemotron-3-diarization": "families/nemotron3_diarization/reference/adapter.py",
        "vitmatte-small-composition-1k": "families/vitmatte/reference/adapter.py",
    }
    for profile, adapter in expected.items():
        assert profile in catalog and catalog[profile].excluded is None, profile
        entry = matrix.row(env, profile)
        assert entry["executable"], (profile, entry["problem"])
        assert entry["native_path"] == adapter
