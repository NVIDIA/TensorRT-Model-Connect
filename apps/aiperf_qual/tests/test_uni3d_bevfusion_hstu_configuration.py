# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification matrix executability tests for stage/pr2960."""

from pathlib import Path

from trtmc_aiperf_qual import matrix, selection
from trtmc_aiperf_qual.config import Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def test_wt_final_2960_profiles_are_executable():
    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    env = Environment({"repo": str(REPOSITORY)})
    expected = {
        "uni3d-b": "families/uni3d/reference/adapter.py",
        "bevfusion-bev-fp32": "families/bevfusion/reference/adapter.py",
        "bevfusion-bev-fp16": "families/bevfusion/reference/adapter.py",
        "bevfusion-bev-fp8": "families/bevfusion/reference/adapter.py",
        "dlrmv3-fp32": "families/hstu/tests/reference/adapter.py",
        "dlrmv3-bf16": "families/hstu/tests/reference/adapter.py",
    }
    for profile, adapter in expected.items():
        assert profile in catalog and catalog[profile].excluded is None, profile
        entry = matrix.row(env, profile)
        assert entry["executable"], (profile, entry["problem"])
        assert entry["native_path"] == adapter
