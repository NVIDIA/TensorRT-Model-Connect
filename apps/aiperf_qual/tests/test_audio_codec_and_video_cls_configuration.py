# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification executability tests for EnCodec, DAC, and ViViT."""

from pathlib import Path

from trtmc_aiperf_qual import matrix, selection
from trtmc_aiperf_qual.config import Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def test_audio_codec_and_video_classification_are_ready_and_executable():
    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    env = Environment({"repo": str(REPOSITORY)})
    expected = {
        "encodec-24khz": "families/encodec/reference/adapter.py",
        "dac-44khz": "families/dac/reference/adapter.py",
        "vivit-b-16x2": "families/vivit/reference/adapter.py",
    }
    for profile, adapter in expected.items():
        assert profile in catalog and catalog[profile].excluded is None, (profile, catalog.get(profile))
        entry = matrix.row(env, profile)
        assert entry["executable"], (profile, entry["problem"])
        assert entry["native_path"] == adapter
