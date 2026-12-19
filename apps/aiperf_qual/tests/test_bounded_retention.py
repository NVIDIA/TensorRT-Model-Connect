# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os

import pytest

from trtmc_aiperf_qual import campaign, retention
from trtmc_aiperf_qual.config import ConfigError, Environment


def test_retention_policy_validates_bounded_failure_limits():
    env = Environment({
        "hf_hub_cache": "/tmp/hf",
        "retention": {
            "bundle": "delete_on_pass",
            "hf_cache": "delete_unused",
            "failed_bundle_budget_bytes": 1024,
            "failed_bundle_ttl_seconds": 3600,
            "failed_hf_budget_bytes": 2048,
            "failed_hf_ttl_seconds": 7200.5,
        },
    })
    assert retention.policies(env) == ("delete_on_pass", "delete_unused")
    limits = retention.failed_limits(env)
    assert limits["failed_bundle_budget_bytes"] == 1024
    assert limits["failed_hf_ttl_seconds"] == 7200.5

    with pytest.raises(ConfigError, match="non-negative integer"):
        retention.policies(Environment({"retention": {"failed_bundle_budget_bytes": -1}}))
    with pytest.raises(ConfigError, match="non-negative integer"):
        retention.policies(Environment({"retention": {"failed_hf_budget_bytes": True}}))
    with pytest.raises(ConfigError, match="non-negative number"):
        retention.policies(Environment({"retention": {"failed_bundle_ttl_seconds": -5}}))


def test_prune_failed_bundles_keeps_small_diagnostics_and_evicts_heavy_binaries(tmp_path):
    bundles = tmp_path / "bundles"
    bundles.mkdir()
    old_fail = bundles / "m-old"
    old_fail.mkdir()
    (old_fail / "m-old.bundle").write_bytes(b"B" * 8192)
    (old_fail / "build.log").write_text("engine build failed\n")
    (old_fail / "error.json").write_text(json.dumps({"error": "oom"}))
    os.utime(old_fail / "m-old.bundle", (1000, 1000))
    os.utime(old_fail / "build.log", (1000, 1000))
    os.utime(old_fail / "error.json", (1000, 1000))
    os.utime(old_fail, (1000, 1000))

    new_fail = bundles / "m-new"
    new_fail.mkdir()
    (new_fail / "m-new.bundle").write_bytes(b"C" * 4096)
    (new_fail / "error.json").write_text(json.dumps({"error": "nan"}))
    os.utime(new_fail / "m-new.bundle", (2000, 2000))
    os.utime(new_fail / "error.json", (2000, 2000))
    os.utime(new_fail, (2000, 2000))

    active_fail = bundles / "m-active"
    active_fail.mkdir()
    (active_fail / "m-active.bundle").write_bytes(b"A" * 8192)
    (active_fail / "error.json").write_text(json.dumps({"error": "prev"}))

    receipt = retention.prune_failed_bundles(
        bundles,
        ["m-old", "m-new", "m-active"],
        budget_bytes=5000,
        active_bundles=["m-active"],
        now=2100,
    )
    assert receipt["evicted"] == ["m-old"]
    assert receipt["protected_skipped"] == ["m-active"]
    assert receipt["reclaimed_bytes"] == 8192
    # Heavy binary removed, small diagnostics preserved.
    assert not (old_fail / "m-old.bundle").exists()
    assert (old_fail / "build.log").read_text() == "engine build failed\n"
    assert (old_fail / "error.json").is_file()
    # Newer failure within remaining budget and active bundle untouched.
    assert (new_fail / "m-new.bundle").is_file()
    assert (active_fail / "m-active.bundle").is_file()

    # TTL eviction cleans up remaining expired failed bundle heavy binary.
    ttl_receipt = retention.prune_failed_bundles(
        bundles,
        ["m-new"],
        ttl_seconds=500,
        now=3000,
    )
    assert ttl_receipt["evicted"] == ["m-new"]
    assert not (new_fail / "m-new.bundle").exists()
    assert (new_fail / "error.json").is_file()


def test_delete_checkpoint_and_prune_protect_personaplex_symlinks_and_datasets(tmp_path):
    """PersonaPlex stores symlinks inside reference_env_root pointing into HF hub cache snapshots/blobs.
    Checkpoint deletion and bounded failure eviction must refuse to break those live symlinks and must
    never touch datasets--* or unfailed repos."""
    hub = tmp_path / "hf-hub"
    ref_root = tmp_path / "ref-envs"

    # Simulate HF cache two-hop symlink layout for nvidia/personaplex-7b-v1.
    pp_root = hub / "models--nvidia--personaplex-7b-v1"
    pp_blob = pp_root / "blobs" / "deadbeef"
    pp_snap = pp_root / "snapshots" / "fdaf4090" / "model.safetensors"
    pp_blob.parent.mkdir(parents=True)
    pp_snap.parent.mkdir(parents=True)
    pp_blob.write_bytes(b"P" * 4096)
    pp_snap.symlink_to(pp_blob)

    pp_env = ref_root / "prepare_voicebench-abc123" / "trtmc-reference" / "personaplex-model"
    pp_env.mkdir(parents=True)
    (pp_env / "model.safetensors").symlink_to(pp_snap)

    # Also create an evictable failed repo, an active repo, and a dataset cache.
    stale_repo = hub / "models--org--failed-old"
    stale_repo.mkdir(parents=True)
    (stale_repo / "weights.bin").write_bytes(b"S" * 4096)

    active_repo = hub / "models--org--still-needed"
    active_repo.mkdir(parents=True)
    (active_repo / "weights.bin").write_bytes(b"R" * 4096)

    dataset_cache = hub / "datasets--hlt-lab--voicebench"
    dataset_cache.mkdir(parents=True)
    (dataset_cache / "data.parquet").write_bytes(b"D" * 4096)

    # Direct delete_checkpoint refuses to delete PersonaPlex while symlinked from ref_root.
    protected_res = retention.delete_checkpoint(hub, "nvidia/personaplex-7b-v1", protected_roots=[ref_root])
    assert protected_res["status"] == "protected"
    assert pp_blob.is_file()
    assert (pp_env / "model.safetensors").exists()

    # Bounded failure pruning evicts ONLY unreferenced failed repo, preserving PersonaPlex, active repo & dataset.
    pruned = retention.prune_failed_checkpoints(
        hub,
        ["nvidia/personaplex-7b-v1", "org/failed-old", "org/still-needed"],
        budget_bytes=0,
        ttl_seconds=0,
        protected_roots=[ref_root],
        active_repos=["org/still-needed"],
    )
    assert pruned["evicted"] == ["org/failed-old"]
    assert set(pruned["protected_skipped"]) == {"nvidia/personaplex-7b-v1", "org/still-needed"}
    assert not stale_repo.exists()
    assert pp_blob.is_file()
    assert active_repo.is_dir()
    assert dataset_cache.is_dir()


def test_personaplex_prepare_voicebench_repairs_dangling_symlinks_on_rerun(tmp_path):
    """After an external cache wipe removes the snapshot target, re-running the symlink overlay logic
    must unlink dangling symlinks instead of crashing with FileExistsError."""
    source = tmp_path / "snapshot"
    source.mkdir()
    (source / "model.safetensors").write_bytes(b"fresh")
    (source / "config.json").write_text("{}")

    target = tmp_path / "personaplex-model"
    target.mkdir()
    deleted_old = tmp_path / "deleted-snapshot" / "model.safetensors"
    (target / "model.safetensors").symlink_to(deleted_old)
    assert (target / "model.safetensors").is_symlink()
    assert not (target / "model.safetensors").exists()

    # Exercise the exact symlink loop from families/personaplex/reference/prepare_voicebench.py.
    for p in source.iterdir():
        if p.name == "config.json":
            continue
        dest = target / p.name
        if dest.is_symlink() and not dest.exists():
            dest.unlink()
        if not dest.exists():
            dest.symlink_to(p)

    assert (target / "model.safetensors").is_symlink()
    assert (target / "model.safetensors").read_bytes() == b"fresh"


def test_campaign_run_all_enforces_bounded_failure_retention_and_protects_ref_symlinks(tmp_path, monkeypatch):
    bundles_root = tmp_path / "bundles"
    hub = tmp_path / "hub"
    ref_root = tmp_path / "ref-envs"
    out_root = tmp_path / "out"
    bundles_root.mkdir()
    hub.mkdir()
    ref_root.mkdir()

    # PersonaPlex-style symlink protection into org/m2.
    m2_blob = hub / "models--org--m2" / "model.safetensors"
    m2_blob.parent.mkdir(parents=True)
    m2_blob.write_bytes(b"2" * 4096)
    (ref_root / "link-to-m2").symlink_to(m2_blob)

    # Create m1 HF cache too.
    m1_blob = hub / "models--org--m1" / "model.safetensors"
    m1_blob.parent.mkdir(parents=True)
    m1_blob.write_bytes(b"1" * 4096)

    def _model(name: str, repo: str) -> dict:
        return {
            "model": name,
            "task": "text_generation",
            "candidate": {"bundle": f"{name}/{name}.bundle", "checkpoint": repo},
            "reference": {"model": repo},
        }

    def fake_run_one(env, model, out):
        out.mkdir(parents=True, exist_ok=True)
        bdir = bundles_root / model["model"]
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / f"{model['model']}.bundle").write_bytes(b"X" * 4096)
        (bdir / "error.json").write_text(json.dumps({"error": "failed"}))
        return {"profile": model["model"], "category": "error", "reason": "oom"}

    monkeypatch.setattr(campaign, "run_one", fake_run_one)
    monkeypatch.setattr(campaign, "_probe_capacity", lambda env, model: (None, None))
    monkeypatch.setattr(campaign.gold_metrics, "preflight_code_sandbox", lambda *a, **k: None)

    env = Environment({
        "bundle_root": str(bundles_root),
        "hf_hub_cache": str(hub),
        "reference_env_root": str(ref_root),
        "retention": {
            "bundle": "delete_on_pass",
            "hf_cache": "delete_unused",
            "failed_bundle_budget_bytes": 0,
            "failed_hf_budget_bytes": 0,
        },
    })
    records = campaign.run_all(
        env,
        [_model("m1", "org/m1"), _model("m2", "org/m2")],
        out_root,
        prefetch_next=False,
        keep_order=True,
    )
    assert len(records) == 2
    # Heavy failed bundles evicted while diagnostics survive.
    assert not (bundles_root / "m1" / "m1.bundle").exists()
    assert (bundles_root / "m1" / "error.json").is_file()
    assert not (bundles_root / "m2" / "m2.bundle").exists()
    assert (bundles_root / "m2" / "error.json").is_file()
    # Unprotected failed checkpoint org/m1 evicted, symlink-protected org/m2 kept!
    assert not (hub / "models--org--m1").exists()
    assert m2_blob.is_file()


def test_prune_failed_bundles_handles_nested_dirs_and_internal_symlinks(tmp_path):
    """A failed bundle directory nested under a family dir and containing an internal symlink must still be
    evicted when over budget, without self-protecting via its own internal symlink."""
    bundles = tmp_path / "bundles"
    nested = bundles / "fam" / "m-nested"
    nested.mkdir(parents=True)
    heavy = nested / "v1.engine"
    heavy.write_bytes(b"E" * 8192)
    (nested / "latest.engine").symlink_to(heavy)
    (nested / "error.json").write_text(json.dumps({"error": "crash"}))

    receipt = retention.prune_failed_bundles(
        bundles,
        ["fam/m-nested"],
        budget_bytes=0,
        protected_roots=[bundles],
    )
    assert receipt["evicted"] == ["fam/m-nested"]
    assert not heavy.exists()
    assert (nested / "error.json").is_file()
