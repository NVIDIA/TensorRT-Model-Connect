# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification executability tests for I-JEPA, ZoeDepth, ViT-MAE, and CogVideoX."""

from pathlib import Path

from trtmc_aiperf_qual import matrix, selection
from trtmc_aiperf_qual.config import Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def test_ijepa_zoedepth_vitmae_and_cogvideo_are_executable():
    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    env = Environment({"repo": str(REPOSITORY)})
    expected = {
        "ijepa-vith14-1k": "families/ijepa/reference/adapter.py",
        "zoedepth-nyu-kitti": "families/zoedepth/reference/adapter.py",
        "vit-mae-base": "families/vit_mae/reference/adapter.py",
        "cogvideox-2b": "families/cogvideo/reference/adapter.py",
    }
    for profile, adapter in expected.items():
        assert profile in catalog and catalog[profile].excluded is None, (profile, catalog.get(profile))
        entry = matrix.row(env, profile)
        assert entry["executable"], (profile, entry["problem"])
        assert entry["native_path"] == adapter
