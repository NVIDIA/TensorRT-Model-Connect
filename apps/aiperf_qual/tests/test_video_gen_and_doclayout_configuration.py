# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification matrix executability tests for stage/pr2958."""

from pathlib import Path

from trtmc_aiperf_qual import matrix, selection
from trtmc_aiperf_qual.config import Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def test_wt_final_2958_profiles_are_executable():
    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    env = Environment({"repo": str(REPOSITORY)})
    expected = {
        "llava-onevision-qwen2-0.5b-ov-video-fp16": "families/llava_onevision/reference/adapter.py",
        "pp-doclayout-v3": "families/pp_doclayout_v3/reference/adapter.py",
        "videomae-base": "families/videomae/reference/adapter.py",
        "cosmos-transfer25-edge": "families/cosmos2_5/reference/adapter.py",
        "cosmos-transfer25-edge-93": "families/cosmos2_5/reference/adapter.py",
        "pika-h3-flex": "families/pika_h3_flex/reference/adapter.py",
    }
    for profile, adapter in expected.items():
        assert profile in catalog and catalog[profile].excluded is None, profile
        entry = matrix.row(env, profile)
        assert entry["executable"], (profile, entry["problem"])
        assert entry["native_path"] == adapter
