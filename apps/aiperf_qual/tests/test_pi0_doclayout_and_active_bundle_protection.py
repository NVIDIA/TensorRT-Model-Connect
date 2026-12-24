# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_qual import campaign, retention
from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment({"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)})


def test_pi0_old_koch_and_pp_doclayout_v2_layout_resolve_cleanly(tmp_path):
    env = _env(tmp_path)

    pi0 = resolve_model("pi0-old-koch-fp32", env)
    assert pi0["reference"]["adapter"] == "families/pi0/reference/adapter.py"
    assert pi0["reference"]["prepare"] == "families/pi0/reference/prepare.py"
    assert pi0["absolute"][0]["suite_definition"]["source"]["module"] == "families/pi0/reference/inputs.py"

    layout = resolve_model("pp-doclayout-v2-layout", env)
    assert layout["reference"]["adapter"] == "families/pp_doclayout_v2/reference/adapter.py"
    assert layout["absolute"][0]["gate"]["checker"] == "families.pp_doclayout_v2.reference.validation:check_box_parity"


def test_campaign_clears_stale_failed_bundle_before_qualify(tmp_path, monkeypatch):
    bundle_root = tmp_path / "engines"
    bdir = bundle_root / "nemotron-3-diarization"
    bdir.mkdir(parents=True)
    bundle_file = bdir / "nemotron-3-diarization.bundle"
    bundle_file.write_bytes(b"bundle-bytes")
    retention.record_failed_bundle(bundle_root, "nemotron-3-diarization", profile="nemotron-3-diarization", now=100.0)
    assert retention.has_failed_ledger_entries(bundle_root, retention.FAILED_BUNDLES_LEDGER)

    saw_cleared_during_qualify = []

    def fake_qualify(model, env, out):
        # Simulate another GPU running prune_failed_bundles() while qualify() is in progress.
        retention.prune_failed_bundles(bundle_root, set(), budget_bytes=0)
        saw_cleared_during_qualify.append(bundle_file.is_file())
        return {"verdict": {"acc": "pass", "perf": "measured", "category": "measured", "lights": {}}}

    monkeypatch.setattr(campaign, "qualify", fake_qualify)
    monkeypatch.setattr(
        campaign.bundles,
        "ensure_bundle",
        lambda env, model, out, py=None: {"status": "reused", "bundle": str(bundle_file), "preexisting": True},
    )
    monkeypatch.setattr(campaign, "reference_python", lambda env, model: "python3")
    model = {
        "model": "nemotron-3-diarization",
        "task": "audio_to_timed_labels",
        "operation": "diarize",
        "candidate": {"bundle": "nemotron-3-diarization/nemotron-3-diarization.bundle"},
        "reference": {},
    }
    env = Environment({
        "repo": str(REPO),
        "bundle_root": str(bundle_root),
        "hf_datasets_cache": str(tmp_path),
    })
    out = tmp_path / "out"
    out.mkdir()
    rec = campaign.run_one(env, model, out)
    assert saw_cleared_during_qualify == [True]
    assert bundle_file.is_file()
    assert rec["category"] == "measured"
