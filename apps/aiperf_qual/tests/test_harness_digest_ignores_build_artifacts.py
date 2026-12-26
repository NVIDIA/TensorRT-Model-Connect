# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression test ensuring harness_digest() ignores setuptools/pip build artifacts under apps/aiperf_qual."""

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_qual import campaign


def test_harness_digest_ignores_build_dist_and_egg_info_artifacts(
    monkeypatch, tmp_path: Path
) -> None:
    pkg = tmp_path / "build" / "apps" / "aiperf_qual"
    src = pkg / "trtmc_aiperf_qual"
    src.mkdir(parents=True)
    (src / "campaign.py").write_text("VALUE = 1\n", encoding="utf-8")

    monkeypatch.setattr(campaign, "PACKAGE", pkg)
    baseline = campaign.harness_digest()

    # In-tree setuptools staging directories (created by older pip versions) must not change the digest.
    staged = pkg / "plugins" / "build" / "lib" / "trtmc_aiperf_plugins"
    staged.mkdir(parents=True)
    (staged / "metrics.py").write_text("M = 1\n", encoding="utf-8")
    (staged / "plugins.yaml").write_text("plugins: []\n", encoding="utf-8")
    dist_dir = pkg / "plugins" / "dist"
    dist_dir.mkdir(parents=True)
    (dist_dir / "meta.yaml").write_text("v: 1\n", encoding="utf-8")
    egg_dir = pkg / "plugins" / "trtmc_aiperf_plugins.egg-info"
    egg_dir.mkdir(parents=True)
    (egg_dir / "entry.yaml").write_text("e: 1\n", encoding="utf-8")

    assert campaign.harness_digest() == baseline

    # A real harness source change still changes the digest, even when an ancestor directory is named 'build'.
    (src / "campaign.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert campaign.harness_digest() != baseline
