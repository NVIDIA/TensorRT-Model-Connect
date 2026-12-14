# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification matrix executability tests for stage/pr2954."""

from pathlib import Path

from trtmc_aiperf_qual import matrix, selection
from trtmc_aiperf_qual.config import Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def test_wt_final_2954_profiles_are_executable():
    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    env = Environment({"repo": str(REPOSITORY)})
    expected = {
        "layoutlmv2-base-uncased": "families/layoutlmv2/reference/adapter.py",
        "layoutlmv3-base": "families/layoutlmv3/reference/adapter.py",
        "lilt-roberta-en-base": "families/lilt/reference/adapter.py",
        "vjepa2-vitl-fpc64-256": "families/vjepa2/reference/adapter.py",
        "xclip-base-patch16-zero-shot": "families/x_clip/reference/adapter.py",
    }
    for profile, adapter in expected.items():
        assert profile in catalog and catalog[profile].excluded is None, profile
        entry = matrix.row(env, profile)
        assert entry["executable"], (profile, entry["problem"])
        assert entry["native_path"] == adapter
