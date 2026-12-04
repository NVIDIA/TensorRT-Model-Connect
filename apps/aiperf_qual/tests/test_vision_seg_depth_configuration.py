# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vision segmentation, Depth Pro, and LCM qualification configuration tests."""

from pathlib import Path

from trtmc_aiperf_qual.config import Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def test_vision_seg_depth_and_lcm_profiles_are_selected_and_executable():
    from trtmc_aiperf_qual import matrix, models, selection

    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    env = Environment({"repo": str(REPOSITORY)})
    expected = {
        "mask2former-swin-large-ade-semantic": "families/mask2former/reference/adapter.py",
        "oneformer-cityscapes-swin-large": "families/oneformer/reference/adapter.py",
        "depth-pro-hf": "families/depth_pro/reference/adapter.py",
        "lcm-dreamshaper-v7": "families/lcm/reference/adapter.py",
    }
    for profile, adapter in expected.items():
        assert catalog[profile].excluded is None, (profile, catalog[profile].excluded)
        entry = matrix.row(env, profile)
        assert entry["executable"], (profile, entry["problem"])
        assert entry["native_path"] == adapter

    lcm = models.resolve_model("lcm-dreamshaper-v7", env)
    assert lcm["catalog_request"]["cfg_scale"] is None
    assert lcm["catalog_request"]["num_steps"] == 4
    assert lcm["reference"]["latent_adapter"] == "families/lcm/reference/adapter.py"
