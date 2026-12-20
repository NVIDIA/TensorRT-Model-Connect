# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import sys
import time

import pytest

from trtmc_aiperf_qual import bundles, campaign, retention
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

    # Exercise the actual sync_source_overlay helper from families/personaplex/reference/prepare_voicebench.py.
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[3] / "families" / "personaplex" / "reference" / "prepare_voicebench.py"
    spec = importlib.util.spec_from_file_location("_test_prepare_voicebench", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.sync_source_overlay(source, target)

    assert (target / "model.safetensors").is_symlink()
    assert (target / "model.safetensors").read_bytes() == b"fresh"
    assert not (target / "config.json").exists()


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


def test_failed_retention_ledger_persists_across_campaigns_and_clears_on_pass(tmp_path, monkeypatch):
    bundles_root = tmp_path / "bundles"
    hub = tmp_path / "hub"
    out_root = tmp_path / "out"
    bundles_root.mkdir()
    hub.mkdir()

    # Campaign 1 records a failed bundle and failed checkpoint in the persistent ledgers.
    old_bundle = bundles_root / "m-old" / "m-old.bundle"
    old_bundle.parent.mkdir(parents=True)
    old_bundle.write_bytes(b"O" * 4096)
    (old_bundle.parent / "error.json").write_text("{}")
    retention.record_failed_bundle(bundles_root, "m-old", now=1000.0, profile="m-old")

    old_ckpt = hub / "models--org--m-old" / "weights.bin"
    old_ckpt.parent.mkdir(parents=True)
    old_ckpt.write_bytes(b"W" * 4096)
    retention.record_failed_checkpoint(hub, "org/m-old", now=1000.0, profile="m-old")

    # Campaign 2 runs a completely unrelated passing model m-ok; TTL pruning must still evict m-old from ledger.
    ok_model = {
        "model": "m-ok",
        "task": "text_generation",
        "candidate": {"bundle": "m-ok/m-ok.bundle", "checkpoint": "org/m-ok"},
        "reference": {"model": "org/m-ok"},
    }
    monkeypatch.setattr(
        campaign,
        "run_one",
        lambda env, model, out: {"profile": model["model"], "category": "pass", "bundle_touched": True},
    )
    monkeypatch.setattr(campaign, "_probe_capacity", lambda env, model: (None, None))
    monkeypatch.setattr(campaign.gold_metrics, "preflight_code_sandbox", lambda *a, **k: None)

    env = Environment({
        "bundle_root": str(bundles_root),
        "hf_hub_cache": str(hub),
        "retention": {
            "bundle": "delete_on_pass",
            "hf_cache": "delete_unused",
            "failed_bundle_ttl_seconds": 60,
            "failed_hf_ttl_seconds": 60,
        },
    })
    records = campaign.run_all(env, [ok_model], out_root, prefetch_next=False, keep_order=True)
    assert len(records) == 1
    assert not old_bundle.exists()
    assert (old_bundle.parent / "error.json").is_file()
    assert not (hub / "models--org--m-old").exists()

    # Passing a previously failed profile reconciles and removes it from the ledger.
    retention.record_failed_bundle(bundles_root, "m-ok", now=1000.0, profile="m-ok")
    ok_bundle = bundles_root / "m-ok" / "m-ok.bundle"
    ok_bundle.parent.mkdir(parents=True, exist_ok=True)
    ok_bundle.write_bytes(b"K" * 4096)
    campaign.run_all(env, [ok_model], out_root / "r2", prefetch_next=False, keep_order=True)
    assert ok_bundle.is_file()


def test_delete_built_unless_error_and_environment_blocked_never_evict_untouched_preexisting_bundle(
    tmp_path, monkeypatch
):
    bundles_root = tmp_path / "bundles"
    hub = tmp_path / "hub"
    out_root = tmp_path / "out"
    bundles_root.mkdir()
    hub.mkdir()

    preexisting = bundles_root / "m-pre" / "m-pre.bundle"
    preexisting.parent.mkdir(parents=True)
    preexisting.write_bytes(b"P" * 4096)
    ckpt = hub / "models--org--m-pre" / "weights.bin"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"C" * 4096)

    model = {
        "model": "m-pre",
        "task": "text_generation",
        "candidate": {"bundle": "m-pre/m-pre.bundle", "checkpoint": "org/m-pre"},
        "reference": {"model": "org/m-pre"},
    }
    monkeypatch.setattr(campaign.gold_metrics, "preflight_code_sandbox", lambda *a, **k: None)
    monkeypatch.setattr(campaign, "_probe_capacity", lambda env, m: ("gpu memory below 80 GiB", None))

    env = Environment({
        "bundle_root": str(bundles_root),
        "hf_hub_cache": str(hub),
        "retention": {
            "bundle": "delete_built_unless_error",
            "hf_cache": "delete_unused",
            "failed_bundle_budget_bytes": 0,
            "failed_hf_budget_bytes": 0,
        },
    })
    records = campaign.run_all(env, [model], out_root, prefetch_next=False, keep_order=True)
    assert records[0]["category"] == "environment-blocked"
    assert preexisting.is_file()
    assert ckpt.is_file()

    # Even if a reused preexisting bundle errors during qualification under delete_built_unless_error,
    # it was not created by this attempt and must not be deleted by bounded failure eviction.
    monkeypatch.setattr(campaign, "_probe_capacity", lambda env, m: (None, None))
    monkeypatch.setattr(
        campaign,
        "run_one",
        lambda e, m, o: {"profile": m["model"], "category": "error", "bundle_touched": False},
    )
    campaign.run_all(env, [model], out_root / "r2", prefetch_next=False, keep_order=True)
    assert preexisting.is_file()


def test_prune_failed_bundles_rejects_path_traversal_outside_bundle_root(tmp_path):
    bundles_root = tmp_path / "bundles"
    bundles_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "important.bundle"
    secret.write_bytes(b"S" * 4096)

    receipt = retention.prune_failed_bundles(bundles_root, ["../outside"], budget_bytes=0)
    assert receipt["evicted"] == []
    assert secret.is_file()


def test_resuming_failed_campaign_and_shared_checkpoint_keep_retained_weights(tmp_path, monkeypatch):
    bundles_root = tmp_path / "bundles"
    hub = tmp_path / "hub"
    out_root = tmp_path / "out"
    bundles_root.mkdir()
    hub.mkdir()

    ckpt = hub / "models--org--shared" / "weights.bin"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"S" * 4096)

    model_a = {
        "model": "profile-a",
        "task": "text_generation",
        "candidate": {"bundle": "profile-a/profile-a.bundle", "checkpoint": "org/shared"},
        "reference": {"model": "org/shared"},
    }
    model_b = {
        "model": "profile-b",
        "task": "text_generation",
        "candidate": {"bundle": "profile-b/profile-b.bundle", "checkpoint": "org/shared"},
        "reference": {"model": "org/shared"},
    }

    monkeypatch.setattr(campaign, "_probe_capacity", lambda env, m: (None, None))
    monkeypatch.setattr(campaign.gold_metrics, "preflight_code_sandbox", lambda *a, **k: None)
    monkeypatch.setattr(campaign, "run_key", lambda env, m: f"key-{m['model']}")

    # Scenario A: Profile A fails its build without any budget/TTL; resuming unchanged must keep checkpoint.
    def fail_a(env, model, out):
        out.mkdir(parents=True, exist_ok=True)
        (out / campaign.RUN_KEY).write_text(f"key-{model['model']}\n")
        (out / "build.json").write_text(json.dumps({"status": "failed", "build_phase": "engine_build", "checkpoint_touched": True}))
        return {"profile": model["model"], "category": "build-failed", "build_phase": "engine_build", "checkpoint_touched": True}

    monkeypatch.setattr(campaign, "run_one", fail_a)
    env_no_limits = Environment({
        "bundle_root": str(bundles_root),
        "hf_hub_cache": str(hub),
        "retention": {"bundle": "delete_on_pass", "hf_cache": "delete_unused"},
    })
    campaign.run_all(env_no_limits, [model_a], out_root, prefetch_next=False, keep_order=True)
    assert ckpt.is_file()

    # Remove ledger to prove resumed skipped profile alone also protects the checkpoint.
    ledger_path = hub / retention.FAILED_CHECKPOINTS_LEDGER
    if ledger_path.exists():
        ledger_path.unlink()
    resumed = campaign.run_all(env_no_limits, [model_a], out_root, prefetch_next=False, keep_order=True)
    assert resumed[0]["status"] == "skipped"
    assert ckpt.is_file()

    # Scenario B: Profile A fails under 24h TTL; separate campaign passes Profile B sharing org/shared.
    env_ttl = Environment({
        "bundle_root": str(bundles_root),
        "hf_hub_cache": str(hub),
        "retention": {"bundle": "delete_on_pass", "hf_cache": "delete_unused", "failed_hf_ttl_seconds": 86400},
    })
    campaign.run_all(env_ttl, [model_a], out_root / "frag-a", prefetch_next=False, keep_order=True)
    assert ckpt.is_file()

    monkeypatch.setattr(
        campaign,
        "run_one",
        lambda env, m, o: {"profile": m["model"], "category": "pass", "bundle_touched": True, "checkpoint_touched": True},
    )
    campaign.run_all(env_ttl, [model_b], out_root / "frag-b", prefetch_next=False, keep_order=True)
    assert ckpt.is_file()


def test_stale_bundle_ledger_does_not_evict_replacement_and_standalone_run_reconciles(tmp_path, monkeypatch):
    bundles_root = tmp_path / "bundles"
    hub = tmp_path / "hub"
    bundles_root.mkdir()
    hub.mkdir()

    # Empty failed bundle directory must not even be registered in the failure ledger.
    empty_dir = bundles_root / "m-empty"
    empty_dir.mkdir()
    retention.record_failed_bundle(bundles_root, "m-empty", profile="m-empty", now=1000.0)
    assert not retention.has_failed_ledger_entries(bundles_root, retention.FAILED_BUNDLES_LEDGER)

    # Record a real failed bundle, then replace it with a fresh valid bundle.
    bdir = bundles_root / "m-repl"
    bdir.mkdir()
    bfile = bdir / "m-repl.bundle"
    bfile.write_bytes(b"OLD" * 2048)
    retention.record_failed_bundle(bundles_root, "m-repl", profile="m-repl", now=1000.0)
    assert retention.has_failed_ledger_entries(bundles_root, retention.FAILED_BUNDLES_LEDGER)

    # Replacement bundle written later has new content/size/inode -> stale ledger must be invalidated, not evicted.
    bfile.unlink()
    bfile.write_bytes(b"NEW-VALID-BUNDLE" * 1024)
    receipt = retention.prune_failed_bundles(bundles_root, [], budget_bytes=0, now=5000.0)
    assert receipt["evicted"] == []
    assert bfile.is_file()
    assert not retention.has_failed_ledger_entries(bundles_root, retention.FAILED_BUNDLES_LEDGER)

    # Standalone run_one() passing reconciles persisted bundle and checkpoint failure ledgers.
    retention.record_failed_bundle(bundles_root, "m-repl", profile="m-repl", now=1000.0)
    retention.record_failed_checkpoint(hub, "org/m-repl", profile="m-repl", now=1000.0)
    model = {
        "model": "m-repl",
        "task": "text_generation",
        "candidate": {"bundle": "m-repl/m-repl.bundle", "checkpoint": "org/m-repl"},
        "reference": {"model": "org/m-repl"},
    }
    env = Environment({
        "bundle_root": str(bundles_root),
        "hf_hub_cache": str(hub),
        "retention": {"bundle": "retain", "hf_cache": "retain"},
    })
    monkeypatch.setattr(campaign.gold_metrics, "preflight_code_sandbox", lambda *a, **k: None)
    monkeypatch.setattr(campaign, "_probe_capacity", lambda *a, **k: (None, None))
    monkeypatch.setattr(campaign, "_missing_family_dsos", lambda *a, **k: [])
    monkeypatch.setattr(campaign, "run_key", lambda *a, **k: "k-repl")
    monkeypatch.setattr(campaign, "warm_selections", lambda *a, **k: None)
    monkeypatch.setattr(campaign, "reference_python", lambda *a, **k: "/usr/bin/python3")
    monkeypatch.setattr(campaign, "prefetch", lambda *a, **k: None)
    monkeypatch.setattr(campaign.bundles, "ensure_bundle", lambda *a, **k: {"status": "reused"})
    monkeypatch.setattr(campaign, "qualify", lambda *a, **k: {"verdict": {"category": "pass"}})

    rec = campaign.run_one(env, model, tmp_path / "standalone-out")
    assert rec["category"] == "pass"
    assert not retention.has_failed_ledger_entries(bundles_root, retention.FAILED_BUNDLES_LEDGER)
    assert not retention.has_failed_ledger_entries(hub, retention.FAILED_CHECKPOINTS_LEDGER)


def test_readonly_cache_and_unmanaged_policies_never_abort_campaign(tmp_path, monkeypatch):
    bundles_root = tmp_path / "bundles"
    hub = tmp_path / "hub"
    out_root = tmp_path / "out"
    bundles_root.mkdir()
    hub.mkdir()

    model = {
        "model": "m-ro",
        "task": "text_generation",
        "candidate": {"bundle": "m-ro/m-ro.bundle", "checkpoint": "org/m-ro"},
        "reference": {"model": "org/m-ro"},
    }
    monkeypatch.setattr(campaign, "_probe_capacity", lambda *a, **k: (None, None))
    monkeypatch.setattr(campaign.gold_metrics, "preflight_code_sandbox", lambda *a, **k: None)
    monkeypatch.setattr(
        campaign,
        "run_one",
        lambda e, m, o: {"profile": m["model"], "category": "error", "bundle_touched": True, "checkpoint_touched": True},
    )

    os.chmod(hub, 0o555)
    os.chmod(bundles_root, 0o555)
    try:
        # Unmanaged default retain policy skips ledger writes and succeeds cleanly.
        env_retain = Environment({"bundle_root": str(bundles_root), "hf_hub_cache": str(hub)})
        recs = campaign.run_all(env_retain, [model], out_root / "r1", prefetch_next=False, keep_order=True)
        assert len(recs) == 1
        assert (out_root / "r1" / "campaign.jsonl").is_file()

        # Even with managed policy on read-only cache, PermissionError in ledger write must not abort campaign.
        env_managed = Environment({
            "bundle_root": str(bundles_root),
            "hf_hub_cache": str(hub),
            "retention": {"bundle": "delete_on_pass", "hf_cache": "delete_unused", "failed_hf_budget_bytes": 1024},
        })
        recs2 = campaign.run_all(env_managed, [model], out_root / "r2", prefetch_next=False, keep_order=True)
        assert len(recs2) == 1
        assert (out_root / "r2" / "campaign.jsonl").is_file()
    finally:
        os.chmod(hub, 0o755)
        os.chmod(bundles_root, 0o755)


def test_incomplete_symlink_scan_defers_checkpoint_deletion(tmp_path):
    hub = tmp_path / "hub"
    ref_root = tmp_path / "ref-envs"
    weights = hub / "models--org--linked" / "weights.bin"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"W" * 4096)

    overlay = ref_root / "env1" / "trtmc-reference" / "locked-dir"
    overlay.mkdir(parents=True)
    link = overlay / "weights.bin"
    link.symlink_to(weights)

    # Permit traversal (execute) but deny directory listing (read) so os.walk fails on locked-dir.
    os.chmod(overlay, 0o111)
    try:
        assert link.read_bytes() == b"W" * 4096
        direct = retention.delete_checkpoint(hub, "org/linked", protected_roots=[ref_root])
        assert direct["status"] == "protected"
        assert "incomplete symlink scan" in direct["reason"]
        assert weights.is_file()

        pruned = retention.prune_failed_checkpoints(
            hub, ["org/linked"], budget_bytes=0, ttl_seconds=0, protected_roots=[ref_root]
        )
        assert pruned["evicted"] == []
        assert "org/linked" in pruned["protected_skipped"]
        assert pruned.get("scan_errors")
        assert weights.is_file()
    finally:
        os.chmod(overlay, 0o755)


def test_failed_capacity_probe_never_evicts_untouched_checkpoint(tmp_path, monkeypatch):
    bundles_root = tmp_path / "bundles"
    hub = tmp_path / "hub"
    out_root = tmp_path / "out"
    bundles_root.mkdir()
    hub.mkdir()
    ckpt = hub / "models--org--pre" / "weights.bin"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"P" * 4096)

    model = {
        "model": "m-probe-fail",
        "task": "text_generation",
        "candidate": {"bundle": "m-probe-fail/m-probe-fail.bundle", "checkpoint": "org/pre"},
        "reference": {"model": "org/pre"},
    }
    monkeypatch.setattr(campaign.gold_metrics, "preflight_code_sandbox", lambda *a, **k: None)
    monkeypatch.setattr(campaign, "_probe_capacity", lambda *a, **k: (None, "platform probe failed: no GPU"))

    env = Environment({
        "bundle_root": str(bundles_root),
        "hf_hub_cache": str(hub),
        "retention": {"bundle": "delete_on_pass", "hf_cache": "delete_unused", "failed_hf_budget_bytes": 0},
    })
    recs = campaign.run_all(env, [model], out_root, prefetch_next=False, keep_order=True)
    assert recs[0]["category"] == "error"
    assert recs[0]["checkpoint_touched"] is False
    assert ckpt.is_file()


def test_new_failure_ttl_uses_recorded_failure_time_not_old_file_mtime(tmp_path):
    hub = tmp_path / "hub"
    bundles_root = tmp_path / "bundles"
    hub.mkdir()
    bundles_root.mkdir()

    # Old checkpoint cached long ago (mtime=1000) fails for the first time at t=10000.
    ckpt = hub / "models--org--old-cached" / "weights.bin"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"C" * 4096)
    os.utime(ckpt, (1000, 1000))
    os.utime(ckpt.parent, (1000, 1000))
    retention.record_failed_checkpoint(hub, "org/old-cached", profile="p1", now=10000.0)

    keep = retention.prune_failed_checkpoints(hub, [], ttl_seconds=3600, now=10100.0)
    assert keep["evicted"] == []
    assert ckpt.is_file()

    expire = retention.prune_failed_checkpoints(hub, [], ttl_seconds=3600, now=13700.0)
    assert expire["evicted"] == ["org/old-cached"]
    assert not ckpt.exists()

    # Same behavior for old bundle directory whose first recorded failure is recent.
    bfile = bundles_root / "old-b" / "old-b.bundle"
    bfile.parent.mkdir(parents=True)
    bfile.write_bytes(b"B" * 4096)
    os.utime(bfile, (1000, 1000))
    os.utime(bfile.parent, (1000, 1000))
    retention.record_failed_bundle(bundles_root, "old-b", profile="p1", now=10000.0)

    keep_b = retention.prune_failed_bundles(bundles_root, [], ttl_seconds=3600, now=10100.0)
    assert keep_b["evicted"] == []
    assert bfile.is_file()

    expire_b = retention.prune_failed_bundles(bundles_root, [], ttl_seconds=3600, now=13700.0)
    assert expire_b["evicted"] == ["old-b"]
    assert not bfile.exists()


def test_pr_t2_sol_relocated_symlinked_ref_env_protects_checkpoint_and_detects_broken(tmp_path):
    """PR-T2 Sol P1-1: Directory symlinks under reference_env_root (relocated venvs) protect HF targets and cycle-check safely."""
    from trtmc_perf_serving import environments

    hub = tmp_path / "hub"
    ckpt = hub / "models--nvidia--personaplex-7b-v1" / "snapshots" / "rev1"
    ckpt.mkdir(parents=True)
    weights = ckpt / "model.safetensors"
    weights.write_bytes(b"W" * 4096)

    # Relocated venv living outside reference_env_root, symlinked into reference_env_root, with a cycle symlink too.
    real_venv = tmp_path / "relocated_venvs" / "personaplex-abc"
    overlay = real_venv / "trtmc-reference" / "personaplex-model"
    overlay.mkdir(parents=True)
    (overlay / "model.safetensors").symlink_to(weights)
    (overlay / "loop").symlink_to(real_venv)

    ref_root = tmp_path / "ref_envs"
    ref_root.mkdir()
    (ref_root / "personaplex-abc").symlink_to(real_venv)

    protected, errors = retention.scan_symlink_targets([ref_root])
    assert errors == []
    assert (hub / "models--nvidia--personaplex-7b-v1").resolve() in protected

    res = retention.prune_failed_checkpoints(
        hub,
        ["nvidia/personaplex-7b-v1"],
        budget_bytes=0,
        protected_roots=[ref_root],
    )
    assert res["evicted"] == []
    assert "nvidia/personaplex-7b-v1" in res["protected_skipped"]
    assert weights.is_file()

    # And _broken_symlinks also descends into directory symlinks safely (even with cycles).
    assert environments._broken_symlinks(ref_root / "personaplex-abc" / "trtmc-reference") == []
    weights.unlink()
    broken = environments._broken_symlinks(ref_root / "personaplex-abc" / "trtmc-reference")
    assert any(p.name == "model.safetensors" for p in broken)


def test_pr_t2_sol_failed_attempt_never_evicts_preexisting_weights_in_unbundled_dir(tmp_path, monkeypatch):
    """PR-T2 Sol P1-2: delete_built_unless_error + 0 budget never deletes pre-existing converted weights when build prep fails."""
    bundles_root = tmp_path / "bundles"
    bdir = bundles_root / "demo"
    bdir.mkdir(parents=True)
    preexisting_weights = bdir / "preexisting.safetensors"
    preexisting_weights.write_bytes(b"P" * 4096)

    env = Environment({
        "repo": str(tmp_path),
        "serve_python": sys.executable,
        "bundle_root": str(bundles_root),
        "hf_hub_cache": str(tmp_path / "hub"),
        "retention": {
            "bundle": "delete_built_unless_error",
            "hf_cache": "retain",
            "failed_bundle_budget_bytes": 0,
        },
    })
    (tmp_path / "hub").mkdir()
    model = {
        "model": "demo",
        "catalog_profile": "demo",
        "family": "demo",
        "task": "text_generation",
        "operation": "generate",
        "candidate": {"bundle": "demo/demo.bundle", "checkpoint": "org/demo", "precision": "fp16"},
        "reference": {"backend": "reference", "precision": "fp16"},
    }
    monkeypatch.setattr(campaign, "reference_python", lambda e, m: sys.executable)
    monkeypatch.setattr(campaign, "prefetch", lambda e, m: None)
    monkeypatch.setattr(campaign, "warm_selections", lambda e, m: None)
    monkeypatch.setattr(campaign, "run_key", lambda e, m: "key-preexisting")
    monkeypatch.setattr(
        bundles,
        "ensure_bundle",
        lambda e, m, o, p: {"status": "failed", "build_phase": "support_resolution", "reason": "prep failed", "preexisting": False},
    )

    out_root = tmp_path / "out"
    recs = campaign.run_all(env, [model], out_root, prefetch_next=False, keep_order=True)
    assert recs[0]["category"] == "build-failed"
    assert recs[0]["bundle_built"] is False
    assert preexisting_weights.is_file()

    # Now if a second attempt creates a NEW partial file alongside the preexisting weights, only the new file is evicted.
    new_partial = bdir / "partial.onnx"

    def _fail_after_writing_partial(e, m, o, p):
        new_partial.write_bytes(b"N" * 4096)
        return {"status": "failed", "build_phase": "engine_build", "reason": "oom", "preexisting": False}

    monkeypatch.setattr(bundles, "ensure_bundle", _fail_after_writing_partial)
    recs2 = campaign.run_all(env, [model], tmp_path / "out2", prefetch_next=False, keep_order=True)
    assert recs2[0]["bundle_built"] is True
    assert not new_partial.exists()
    assert preexisting_weights.is_file()


def test_pr_t2_sol_resume_restores_failure_age_and_bundle_ownership_when_bounds_enabled_later(tmp_path, monkeypatch):
    """PR-T2 Sol P1-3: Fail with retention disabled, then enable TTL + bundle budget and resume:
    checkpoint keeps failure age (not old file mtime), and failed bundle IS evicted."""
    hub = tmp_path / "hub"
    ckpt = hub / "models--org--aged" / "weights.bin"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"C" * 4096)
    old_ts = time.time() - 7 * 86400  # 7 days old on disk
    os.utime(ckpt, (old_ts, old_ts))
    os.utime(ckpt.parent, (old_ts, old_ts))

    bundles_root = tmp_path / "bundles"
    bdir = bundles_root / "aged"
    bdir.mkdir(parents=True)

    model = {
        "model": "aged",
        "catalog_profile": "aged",
        "family": "demo",
        "task": "text_generation",
        "operation": "generate",
        "candidate": {"bundle": "aged/aged.bundle", "checkpoint": "org/aged", "precision": "fp16"},
        "reference": {"backend": "reference", "precision": "fp16"},
    }
    monkeypatch.setattr(campaign, "reference_python", lambda e, m: sys.executable)
    monkeypatch.setattr(campaign, "prefetch", lambda e, m: None)
    monkeypatch.setattr(campaign, "warm_selections", lambda e, m: None)
    monkeypatch.setattr(campaign, "run_key", lambda e, m: "key-resume-age")

    def _build_and_fail(e, m, o, p):
        (bdir / "aged.bundle").write_bytes(b"B" * 4096)
        return {"status": "failed", "build_phase": "engine_build", "reason": "build failed", "preexisting": False}

    monkeypatch.setattr(bundles, "ensure_bundle", _build_and_fail)

    out_root = tmp_path / "out"
    # Run 1: retention completely disabled -> no ledgers written yet, failure happens NOW.
    env_disabled = Environment({
        "repo": str(tmp_path),
        "serve_python": sys.executable,
        "bundle_root": str(bundles_root),
        "hf_hub_cache": str(hub),
        "retention": {"bundle": "retain", "hf_cache": "retain"},
    })
    recs1 = campaign.run_all(env_disabled, [model], out_root, prefetch_next=False, keep_order=True)
    assert recs1[0]["category"] == "build-failed"
    assert (bdir / "aged.bundle").is_file()
    assert ckpt.is_file()

    # Run 2: enable 24h HF TTL + 0-byte bundle budget and resume the same out_root.
    env_bounded = Environment({
        "repo": str(tmp_path),
        "serve_python": sys.executable,
        "bundle_root": str(bundles_root),
        "hf_hub_cache": str(hub),
        "retention": {
            "bundle": "delete_built_unless_error",
            "hf_cache": "delete_unused",
            "failed_bundle_budget_bytes": 0,
            "failed_hf_ttl_seconds": 86400,
        },
    })
    recs2 = campaign.run_all(env_bounded, [model], out_root, prefetch_next=False, keep_order=True)
    assert recs2[0]["status"] == "skipped"
    assert recs2[0]["category"] == "build-failed"
    # Failed bundle MUST be reclaimed on resume!
    assert not (bdir / "aged.bundle").exists()
    # Checkpoint failed seconds ago (even though file mtime is 7 days old), so 24h TTL MUST NOT evict it!
    assert ckpt.is_file()
    ledger = retention._read_failure_ledger(hub, retention.FAILED_CHECKPOINTS_LEDGER)
    assert "org/aged" in ledger
    assert abs(time.time() - float(ledger["org/aged"]["failed_at"])) < 60.0


def test_pr_t2_sol_r2_p1_dir_swap_during_pruning_never_deletes_outside_bundle_root(tmp_path, monkeypatch):
    """PR-T2 Sol R2 P1-1: Replacing a nested dir with a symlink mid-prune must not delete files outside bundle_root."""
    import shutil

    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "victim.engine"
    secret.write_bytes(b"S" * 4096)

    bundles_root = tmp_path / "bundles"
    nested = bundles_root / "failed" / "sub"
    nested.mkdir(parents=True)
    (nested / "local.engine").write_bytes(b"L" * 4096)

    real_listdir = os.listdir
    swapped = {"done": False}

    def racing_listdir(fd):
        entries = real_listdir(fd)
        if not swapped["done"] and "sub" in entries:
            swapped["done"] = True
            shutil.rmtree(nested)
            nested.symlink_to(outside)
        return entries

    monkeypatch.setattr(retention.os, "listdir", racing_listdir)
    retention.prune_failed_bundles(bundles_root, ["failed"], budget_bytes=0)
    assert swapped["done"] is True
    assert secret.is_file()


def test_pr_t2_sol_r2_p1_nested_active_and_cross_bundle_symlink_protected_but_self_link_not(tmp_path):
    """PR-T2 Sol R2 P1-2: Failed parent cannot swallow active child, cross-bundle symlinks protect target, self-links do not."""
    bundles_root = tmp_path / "bundles"
    parent_file = bundles_root / "group" / "parent.engine"
    child_file = bundles_root / "group" / "active_child" / "child.engine"
    parent_file.parent.mkdir(parents=True)
    child_file.parent.mkdir(parents=True)
    parent_file.write_bytes(b"P" * 4096)
    child_file.write_bytes(b"C" * 4096)

    # Active nested bundle must protect its parent from being pruned.
    res = retention.prune_failed_bundles(
        bundles_root, ["group"], budget_bytes=0, active_bundles=["group/active_child"]
    )
    assert "group" in res["protected_skipped"]
    assert child_file.is_file()
    assert parent_file.is_file()

    # Cross-bundle symlink in bundle_root protects the failed bundle; internal self-symlink does not.
    shared = bundles_root / "failed_shared"
    shared.mkdir()
    shared_w = shared / "weights.bundle"
    shared_w.write_bytes(b"W" * 4096)
    later = bundles_root / "later_profile"
    later.mkdir()
    (later / "weights.bundle").symlink_to(shared_w)

    self_only = bundles_root / "failed_self"
    self_only.mkdir()
    self_w = self_only / "weights.bundle"
    self_w.write_bytes(b"S" * 4096)
    (self_only / "latest.bundle").symlink_to(self_w)

    res2 = retention.prune_failed_bundles(bundles_root, ["failed_shared", "failed_self"], budget_bytes=0)
    assert "failed_shared" in res2["protected_skipped"]
    assert shared_w.is_file()
    assert "failed_self" in res2["evicted"]
    assert not self_w.exists()


def test_pr_t2_sol_r2_p1_in_root_symlink_alias_preserves_file_ownership(tmp_path):
    """PR-T2 Sol R2 P1-3: owned_files keyed via an in-root symlink alias must still protect untouched files."""
    bundles_root = tmp_path / "bundles"
    canonical = bundles_root / "canonical" / "model"
    canonical.mkdir(parents=True)
    preexisting = canonical / "converted.safetensors"
    failed_part = canonical / "partial.engine"
    preexisting.write_bytes(b"K" * 4096)
    failed_part.write_bytes(b"F" * 4096)
    (bundles_root / "alias").symlink_to(bundles_root / "canonical")

    retention.record_failed_bundle(
        bundles_root, "alias/model", profile="m", owned_files=["partial.engine"], built=True
    )
    res = retention.prune_failed_bundles(
        bundles_root,
        ["alias/model"],
        budget_bytes=0,
        owned_files={"alias/model": ["partial.engine"]},
    )
    assert "canonical/model" in res["evicted"]
    assert not failed_part.exists()
    assert preexisting.is_file()


def test_pr_t2_sol_r2_p1_resume_does_not_transfer_stale_ownership_to_replacement_file(tmp_path):
    """PR-T2 Sol R2 P1-4: Replaced files whose identity changed must not inherit old owned_files on resume."""
    bundles_root = tmp_path / "bundles"
    bdir = bundles_root / "shared"
    bdir.mkdir(parents=True)
    file_a = bdir / "a.engine"
    file_b = bdir / "b.engine"
    file_a.write_bytes(b"A" * 4096)

    retention.record_failed_bundle(bundles_root, "shared", profile="p1", owned_files=["a.engine"], built=True)
    # Replace a.engine with a freshly converted file (different size/inode).
    file_a.unlink()
    file_a.write_bytes(b"R" * 8192)
    file_b.write_bytes(b"B" * 4096)

    retention.record_failed_bundle(
        bundles_root, "shared", profile="p2", owned_files=["b.engine"], built=True, preserve_existing=True
    )
    res = retention.prune_failed_bundles(bundles_root, [], budget_bytes=0)
    assert "shared" in res["evicted"]
    assert not file_b.exists()
    assert file_a.is_file() and file_a.read_bytes() == b"R" * 8192


def test_pr_t2_sol_r2_p1_built_only_retention_never_evicts_reused_prebuilt_ledger_entry(tmp_path):
    """PR-T2 Sol R2 P1-5: Switching to delete_built_unless_error must not delete a reused bundle recorded under an earlier policy."""
    bundles_root = tmp_path / "bundles"
    prebuilt_dir = bundles_root / "prebuilt"
    built_dir = bundles_root / "built"
    prebuilt_dir.mkdir(parents=True)
    built_dir.mkdir(parents=True)
    (prebuilt_dir / "prebuilt.bundle").write_bytes(b"P" * 4096)
    (built_dir / "built.bundle").write_bytes(b"B" * 4096)

    retention.record_failed_bundle(bundles_root, "prebuilt", profile="p1", built=False)
    retention.record_failed_bundle(bundles_root, "built", profile="p2", built=True)

    res = retention.prune_failed_bundles(bundles_root, [], budget_bytes=0, built_only=True)
    assert "prebuilt" in res["protected_skipped"]
    assert (prebuilt_dir / "prebuilt.bundle").is_file()
    assert "built" in res["evicted"]
    assert not (built_dir / "built.bundle").exists()


def test_pr_t2_sol_r2_p1_hf_cleanup_protects_symlinks_inside_site_packages(tmp_path):
    """PR-T2 Sol R2 P1-6: Live symlinks inside site-packages must still protect HF checkpoints."""
    hub = tmp_path / "hub"
    blob = hub / "models--org--pkg" / "blobs" / "weights.safetensors"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"W" * 4096)

    ref_root = tmp_path / "ref-envs"
    pkg_dir = ref_root / "venv" / "lib" / "python3.12" / "site-packages" / "my_pkg"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "weights.safetensors").symlink_to(blob)

    res = retention.prune_failed_checkpoints(
        hub, ["org/pkg"], budget_bytes=0, protected_roots=[ref_root]
    )
    assert "org/pkg" in res["protected_skipped"]
    assert blob.is_file()


def test_pr_t2_sol_r2_p1_old_failure_does_not_expire_fresh_hf_revision_on_resume(tmp_path, monkeypatch):
    """PR-T2 Sol R2 P1-7: Resuming a 7-day-old failure must not delete a freshly downloaded HF revision."""
    bundles_root = tmp_path / "bundles"
    hub = tmp_path / "hub"
    out_root = tmp_path / "out"
    bundles_root.mkdir()
    hub.mkdir()

    snap_old = hub / "models--org--rev" / "snapshots" / "oldrev" / "model.safetensors"
    snap_old.parent.mkdir(parents=True)
    snap_old.write_bytes(b"O" * 4096)

    model = {
        "model": "rev-model",
        "task": "text_generation",
        "candidate": {"bundle": "rev/rev.bundle", "checkpoint": "org/rev"},
        "reference": {"model": "org/rev"},
    }
    monkeypatch.setattr(campaign, "_probe_capacity", lambda env, m: (None, None))
    monkeypatch.setattr(campaign, "_missing_family_dsos", lambda env, m: [])
    monkeypatch.setattr(campaign, "run_key", lambda env, m: "key-rev-1")
    monkeypatch.setattr(campaign, "warm_selections", lambda env, m: None)
    monkeypatch.setattr(campaign, "reference_python", lambda env, m: sys.executable)
    monkeypatch.setattr(campaign, "prefetch", lambda env, m: None)
    monkeypatch.setattr(
        campaign.bundles,
        "ensure_bundle",
        lambda env, m, out, py: (_ for _ in ()).throw(RuntimeError("build failed")),
    )

    env_old = Environment({
        "bundle_root": str(bundles_root),
        "hf_hub_cache": str(hub),
        "retention": {"bundle": "retain", "hf_cache": "retain"},
    })
    campaign.run_all(env_old, [model], out_root, prefetch_next=False, keep_order=True)
    # Age the failure_evidence timestamp by 7 days.
    ret_path = out_root / "rev-model" / "retention.json"
    ret_data = json.loads(ret_path.read_text())
    ret_data["failure_evidence"]["failed_at"] = time.time() - 7 * 86400
    ret_path.write_text(json.dumps(ret_data, indent=2))

    # Populate a fresh revision in the same HF repo before resuming under a 24h TTL.
    snap_new = hub / "models--org--rev" / "snapshots" / "newrev" / "model.safetensors"
    snap_new.parent.mkdir(parents=True)
    snap_new.write_bytes(b"N" * 8192)

    env_ttl = Environment({
        "bundle_root": str(bundles_root),
        "hf_hub_cache": str(hub),
        "retention": {
            "bundle": "retain",
            "hf_cache": "delete_unused",
            "failed_hf_ttl_seconds": 86400,
        },
    })
    recs = campaign.run_all(env_ttl, [model], out_root, prefetch_next=False, keep_order=True)
    assert recs[0]["status"] == "skipped"
    assert snap_new.is_file()


def test_pr_t2_sol_r2_p2_symlink_loop_and_concurrent_ledger_writes(tmp_path):
    """PR-T2 Sol R2 P2-1 & P2-2: Symlink loop defers cleanup cleanly; concurrent ledger writers lose no entries."""
    from concurrent.futures import ThreadPoolExecutor
    import threading

    # P2-1: Self-referencing symlink loop must not raise RuntimeError.
    hub = tmp_path / "hub"
    blob = hub / "models--org--loop" / "model.safetensors"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"L" * 4096)
    ref_root = tmp_path / "ref-envs"
    ref_root.mkdir()
    (ref_root / "self_loop").symlink_to(ref_root / "self_loop")

    res = retention.prune_failed_checkpoints(
        hub, ["org/loop"], budget_bytes=0, protected_roots=[ref_root]
    )
    assert res["evicted"] == []
    assert "org/loop" in res["protected_skipped"]
    assert res.get("scan_errors")
    assert blob.is_file()

    # P2-2: Concurrent ledger writes for distinct repos must retain every entry.
    repos = [f"org/m{i}" for i in range(8)]
    for repo in repos:
        d = hub / ("models--" + repo.replace("/", "--"))
        d.mkdir(parents=True, exist_ok=True)
        (d / "weights.bin").write_bytes(b"X" * 128)
    barrier = threading.Barrier(len(repos))

    def writer(repo: str) -> None:
        barrier.wait()
        retention.record_failed_checkpoint(hub, repo, profile=repo)

    with ThreadPoolExecutor(max_workers=len(repos)) as pool:
        list(pool.map(writer, repos))
    ledger = retention._read_failure_ledger(hub, retention.FAILED_CHECKPOINTS_LEDGER)
    assert set(repos).issubset(set(ledger.keys()))


def test_pr_t2_sol_r2_p2_standalone_run_one_updates_ledgers_and_enforces_zero_budget(tmp_path, monkeypatch):
    """PR-T2 Sol R2 P2-3: Standalone run_one must enforce zero-budget bundle eviction and protect failed shared checkpoints."""
    bundles_root = tmp_path / "bundles"
    hub = tmp_path / "hub"
    bundles_root.mkdir()
    hub.mkdir()
    ckpt = hub / "models--org--shared" / "model.safetensors"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"S" * 4096)

    failed_model = {
        "model": "standalone-fail",
        "task": "text_generation",
        "candidate": {"bundle": "sf/sf.bundle", "checkpoint": "org/shared"},
        "reference": {"model": "org/shared"},
    }
    pass_model = {
        "model": "later-pass",
        "task": "text_generation",
        "candidate": {"bundle": "lp/lp.bundle", "checkpoint": "org/shared"},
        "reference": {"model": "org/shared"},
    }

    monkeypatch.setattr(campaign, "_probe_capacity", lambda env, m: (None, None))
    monkeypatch.setattr(campaign, "_missing_family_dsos", lambda env, m: [])
    monkeypatch.setattr(campaign, "run_key", lambda env, m: f"key-{m['model']}")
    monkeypatch.setattr(campaign, "warm_selections", lambda env, m: None)
    monkeypatch.setattr(campaign, "reference_python", lambda env, m: sys.executable)
    monkeypatch.setattr(campaign, "prefetch", lambda env, m: None)

    def fake_build(env, m, out, py):
        bpath = bundles_root / m["candidate"]["bundle"]
        bpath.parent.mkdir(parents=True, exist_ok=True)
        bpath.write_bytes(b"B" * 4096)
        if m["model"] == "standalone-fail":
            raise RuntimeError("engine build failed after partial output")
        return {"status": "built", "bundle": str(bpath)}

    monkeypatch.setattr(campaign.bundles, "ensure_bundle", fake_build)
    monkeypatch.setattr(
        campaign,
        "qualify",
        lambda m, env, out: {"verdict": {"category": "pass", "acc": "pass", "perf": "measured"}},
    )

    env = Environment({
        "bundle_root": str(bundles_root),
        "hf_hub_cache": str(hub),
        "retention": {
            "bundle": "delete_built_unless_error",
            "hf_cache": "delete_unused",
            "failed_bundle_budget_bytes": 0,
        },
    })
    rec = campaign.run_one(env, failed_model, tmp_path / "out_single")
    assert rec["category"] == "build-failed"
    # Zero-budget failed bundle must be evicted immediately by standalone run_one.
    assert not (bundles_root / "sf" / "sf.bundle").exists()
    # Shared checkpoint must be recorded in the HF ledger so a later passing fragment does not delete it.
    assert retention.is_failed_checkpoint(hub, "org/shared")

    recs_pass = campaign.run_all(env, [pass_model], tmp_path / "out_pass", prefetch_next=False, keep_order=True)
    assert recs_pass[0]["category"] == "pass"
    assert ckpt.is_file()


def test_pr_t2_sol_r3_p1_moved_open_subdir_and_root_symlink_swap_do_not_delete_outside_root(tmp_path, monkeypatch):
    """PR-T2 Sol R3 P1-1: Moving an open nested directory outside bundle_root or swapping bundle_root with a
    symlink after candidate selection must never unlink files outside the original root."""
    root = tmp_path / "bundles"
    moved = tmp_path / "saved"
    part = root / "failed" / "sub" / "part.engine"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"E" * 4096)

    real_listdir = os.listdir
    swapped = False

    def move_once(arg):
        nonlocal swapped
        entries = real_listdir(arg)
        if not swapped and "part.engine" in entries:
            swapped = True
            part.parent.rename(moved)
        return entries

    monkeypatch.setattr(os, "listdir", move_once)
    res = retention.prune_failed_bundles(root, ["failed"], budget_bytes=0)
    assert res["evicted"] == []
    assert (moved / "part.engine").is_file()

    # Swapping bundle_root to a symlink after scanning must stay pinned to the original root_fd.
    root2 = tmp_path / "bundles2"
    outside = tmp_path / "outside"
    (root2 / "b1").mkdir(parents=True)
    (root2 / "b1" / "part.engine").write_bytes(b"A" * 4096)
    (outside / "b1").mkdir(parents=True)
    outside_file = outside / "b1" / "part.engine"
    outside_file.write_bytes(b"KEEP" * 1024)
    real_scan = retention._scan_symlink_protection

    def swap_root_after_scan(roots):
        out = real_scan(roots)
        if not root2.is_symlink():
            backup = tmp_path / "bundles2_orig"
            root2.rename(backup)
            root2.symlink_to(outside)
        return out

    monkeypatch.setattr(os, "listdir", real_listdir)
    monkeypatch.setattr(retention, "_scan_symlink_protection", swap_root_after_scan)
    retention.prune_failed_bundles(root2, ["b1"], budget_bytes=0)
    assert outside_file.is_file()


def test_pr_t2_sol_r3_p1_symlinked_active_bundle_and_external_parent_symlink_protected(tmp_path):
    """PR-T2 Sol R3 P1-2: Both symlinked active bundle directories and external symlinks to a failed bundle's
    parent directory must protect reachable files from pruning."""
    root = tmp_path / "bundles"
    used = root / "group" / "real" / "used.bundle"
    used.parent.mkdir(parents=True)
    used.write_bytes(b"U" * 4096)
    (root / "group" / "alias").symlink_to(used.parent)

    res = retention.prune_failed_bundles(root, ["group"], active_bundles=["group/alias"], budget_bytes=0)
    assert res["evicted"] == []
    assert used.is_file()

    # External symlink in protected_roots pointing to a parent directory of the failed bundle.
    ext = tmp_path / "ref_env"
    ext.mkdir()
    parent_target = root / "parent"
    failed_file = parent_target / "failed" / "weights.engine"
    failed_file.parent.mkdir(parents=True)
    failed_file.write_bytes(b"W" * 4096)
    (ext / "parent_alias").symlink_to(parent_target)

    res2 = retention.prune_failed_bundles(
        root, ["parent/failed"], protected_roots=[ext], budget_bytes=0
    )
    assert res2["evicted"] == []
    assert "parent/failed" in res2["protected_skipped"]
    assert failed_file.is_file()


def test_pr_t2_sol_r3_p1_in_memory_failures_still_enforce_identity_and_never_widen_ownership(tmp_path):
    """PR-T2 Sol R3 P1-3 & P1-4: Replaced bundles/checkpoints must not be evicted even when still in memory,
    and a reused failure must not widen earlier partial owned_files to pre-existing weights."""
    root = tmp_path / "bundles"
    part = root / "failed" / "part.engine"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"OLD" * 1024)
    retention.record_failed_bundle(root, "failed", profile="p1", owned_files=["part.engine"], built=True)
    replacement = part.with_suffix(".next")
    replacement.write_bytes(b"REPLACEMENT" * 1024)
    replacement.replace(part)

    res = retention.prune_failed_bundles(root, ["failed"], budget_bytes=0, owned_files={"failed": ["part.engine"]})
    assert res["evicted"] == []
    assert part.is_file()

    # P1-3 checkpoint variant.
    hub = tmp_path / "hub"
    old = hub / "models--org--repo" / "snapshots" / "old" / "weights.bin"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"O" * 4096)
    retention.record_failed_checkpoint(hub, "org/repo", profile="p1", now=10)
    fresh = hub / "models--org--repo" / "snapshots" / "fresh" / "weights.bin"
    fresh.parent.mkdir(parents=True)
    fresh.write_bytes(b"F" * 4096)
    res_cp = retention.prune_failed_checkpoints(hub, ["org/repo"], budget_bytes=0)
    assert res_cp["evicted"] == []
    assert fresh.is_file()

    # P1-4 reused bundle failure must not widen owned_files.
    shared = root / "shared"
    shared.mkdir(parents=True)
    preexisting = shared / "preexisting.safetensors"
    built_eng = shared / "built.engine"
    preexisting.write_bytes(b"KEEP" * 1024)
    built_eng.write_bytes(b"DROP" * 1024)
    retention.record_failed_bundle(root, "shared", profile="builder", owned_files=["built.engine"], built=True)
    retention.record_failed_bundle(root, "shared", profile="reuser", built=False)
    retention.prune_failed_bundles(root, [], budget_bytes=0)
    assert preexisting.is_file()
    assert not built_eng.exists()


def test_pr_t2_sol_r3_p1_hf_second_revision_preserves_prior_profile_and_legacy_ttl_checks_mtime(tmp_path):
    """PR-T2 Sol R3 P1-5 & P1-7 & P2-1 & P2-2: Adding revision B keeps profile A's unresolved failure;
    fingerprintless legacy ledgers respect fresh mtimes; CAS prevents stale prune from dropping new entries;
    bundle budget counts only evictable heavy bytes."""
    from unittest.mock import patch

    hub = tmp_path / "hub"
    rev_a = hub / "models--org--repo" / "snapshots" / "revA" / "weights.bin"
    rev_a.parent.mkdir(parents=True)
    rev_a.write_bytes(b"A" * 4096)
    retention.record_failed_checkpoint(hub, "org/repo", profile="prof-a", now=100)

    rev_b = hub / "models--org--repo" / "snapshots" / "revB" / "weights.bin"
    rev_b.parent.mkdir(parents=True)
    rev_b.write_bytes(b"B" * 4096)
    retention.record_failed_checkpoint(hub, "org/repo", profile="prof-b", now=200)
    retention.clear_failed_checkpoint(hub, "org/repo", profile="prof-b")
    assert retention.is_failed_checkpoint(hub, "org/repo")

    # P1-7: Legacy ledger without artifact_fingerprint must not TTL-evict fresh revision.
    hub_legacy = tmp_path / "hub_legacy"
    fresh_rev = hub_legacy / "models--org--fresh" / "snapshots" / "rev2" / "weights.bin"
    fresh_rev.parent.mkdir(parents=True)
    fresh_rev.write_bytes(b"NEW" * 1024)
    (hub_legacy / retention.FAILED_CHECKPOINTS_LEDGER).write_text(
        json.dumps({"org/fresh": {"failed_at": 100.0, "profile": "old", "profiles": ["old"]}})
    )
    res_leg = retention.prune_failed_checkpoints(hub_legacy, [], ttl_seconds=86400)
    assert res_leg["evicted"] == []
    assert fresh_rev.is_file()

    # P2-1: Concurrent new failure generation survives stale prune CAS.
    hub_cas = tmp_path / "hub_cas"
    old_f = hub_cas / "models--org--cas" / "snapshots" / "old" / "weights.bin"
    old_f.parent.mkdir(parents=True)
    old_f.write_bytes(b"1" * 1024)
    retention.record_failed_checkpoint(hub_cas, "org/cas", profile="old", now=10)
    old_f.unlink()
    fresh_f = hub_cas / "models--org--cas" / "snapshots" / "fresh" / "weights.bin"
    fresh_f.parent.mkdir(parents=True)
    fresh_f.write_bytes(b"2" * 1024)
    real_fp = retention._checkpoint_artifact_fingerprint
    injected = False

    def inject_new_entry(directory):
        nonlocal injected
        out = real_fp(directory)
        if not injected:
            injected = True
            retention.record_failed_checkpoint(hub_cas, "org/cas", profile="new")
        return out

    with patch.object(retention, "_checkpoint_artifact_fingerprint", side_effect=inject_new_entry):
        retention.prune_failed_checkpoints(hub_cas, [], budget_bytes=0)
    assert fresh_f.is_file()
    assert retention.is_failed_checkpoint(hub_cas, "org/cas")

    # P2-2: Bundle budget counts only evictable heavy bytes (not kept small JSON diagnostics).
    broot = tmp_path / "budget_bundles"
    (broot / "older").mkdir(parents=True)
    (broot / "newer").mkdir(parents=True)
    (broot / "older" / "part.engine").write_bytes(b"x" * 20)
    (broot / "older" / "run.json").write_bytes(b"d" * 90)
    (broot / "newer" / "part.engine").write_bytes(b"y" * 60)
    os.utime(broot / "older" / "part.engine", (10, 10))
    os.utime(broot / "older" / "run.json", (10, 10))
    os.utime(broot / "older", (10, 10))
    os.utime(broot / "newer" / "part.engine", (20, 20))
    os.utime(broot / "newer", (20, 20))
    res_b = retention.prune_failed_bundles(broot, ["older", "newer"], budget_bytes=70)
    assert res_b["evicted"] == ["older"]
    assert (broot / "newer" / "part.engine").is_file()
    assert (broot / "older" / "run.json").is_file()


def test_pr_t2_sol_r3_p1_local_model_dir_failed_build_does_not_claim_unread_hf_checkpoint(tmp_path, monkeypatch):
    """PR-T2 Sol R3 P1-6: A failed standalone build on a candidate.model_directory model must not claim or
    evict an unread pre-existing HF hub checkpoint."""
    hub = tmp_path / "hub"
    ckpt = hub / "models--org--unread" / "snapshots" / "rev1" / "model.safetensors"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"KEEP" * 1024)
    local_dir = tmp_path / "local_model"
    local_dir.mkdir()
    bundles_root = tmp_path / "bundles"
    bundles_root.mkdir()

    model = {
        "model": "local-model",
        "family": "demo",
        "candidate": {"checkpoint": "org/unread", "model_directory": str(local_dir), "bundle": "lm/lm.bundle"},
        "reference": {"model": "org/unread", "backend": "reference"},
    }
    monkeypatch.setattr(campaign, "_probe_capacity", lambda env, m: (None, None))
    monkeypatch.setattr(campaign, "_missing_family_dsos", lambda env, m: [])
    monkeypatch.setattr(campaign, "run_key", lambda env, m: "key-local")
    monkeypatch.setattr(campaign, "warm_selections", lambda env, m: None)
    monkeypatch.setattr(campaign, "reference_python", lambda env, m: sys.executable)
    monkeypatch.setattr(campaign.bundles, "ensure_bundle", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("bad descriptor")))

    env = Environment({
        "bundle_root": str(bundles_root),
        "hf_hub_cache": str(hub),
        "retention": {"bundle": "retain", "hf_cache": "delete_unused", "failed_hf_budget_bytes": 0},
    })
    rec = campaign.run_one(env, model, tmp_path / "out")
    assert rec["category"] == "build-failed"
    assert rec["checkpoint_touched"] is False
    assert ckpt.is_file()
    assert not retention.is_failed_checkpoint(hub, "org/unread")


def test_pr_t2_sol_r3_p2_resume_clears_pass_tolerates_torn_json_and_sigint_aborts_prefetch(tmp_path, monkeypatch):
    """PR-T2 Sol R3 P2-3, P2-4, P2-5: Skipped passing run clears obsolete ledger pin; torn result JSON
    triggers clean rerun; SIGINT propagates promptly without waiting for lookahead prefetch."""
    import threading
    import time

    hub = tmp_path / "hub"
    ckpt = hub / "models--org--passed" / "snapshots" / "rev1" / "weights.bin"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"W" * 1024)
    retention.record_failed_checkpoint(hub, "org/passed", profile="m-pass")

    out_root = tmp_path / "out"
    (out_root / "m-pass").mkdir(parents=True)
    (out_root / "m-pass" / campaign.RUN_KEY).write_text("key-m-pass\n")
    (out_root / "m-pass" / "report.json").write_text(json.dumps({"verdict": {"category": "pass"}}))

    (out_root / "m-torn").mkdir(parents=True)
    (out_root / "m-torn" / campaign.RUN_KEY).write_text("key-m-torn\n")
    (out_root / "m-torn" / "build.json").write_text('{"status":')

    models = [
        {"model": "m-pass", "candidate": {"checkpoint": "org/passed"}, "reference": {"model": "org/passed"}},
        {"model": "m-torn", "candidate": {"checkpoint": "org/torn"}, "reference": {"model": "org/torn"}},
    ]
    monkeypatch.setattr(campaign, "_probe_capacity", lambda env, m: (None, None))
    monkeypatch.setattr(campaign, "_missing_family_dsos", lambda env, m: [])
    monkeypatch.setattr(campaign, "run_key", lambda env, m: f"key-{m['model']}")
    monkeypatch.setattr(campaign, "run_one", lambda env, m, out: {"profile": m["model"], "category": "pass"})

    env = Environment({"hf_hub_cache": str(hub), "retention": {"hf_cache": "delete_unused"}})
    recs = campaign.run_all(env, models, out_root, prefetch_next=False, keep_order=True)
    assert [r["category"] for r in recs] == ["pass", "pass"]
    assert recs[0]["status"] == "skipped"
    assert not retention.is_failed_checkpoint(hub, "org/passed")
    assert not ckpt.exists()

    # P2-5: SIGINT does not block waiting for a long lookahead prefetch.
    started = threading.Event()
    release = threading.Event()

    def slow_prefetch(env, m):
        started.set()
        release.wait(10.0)

    def interrupt_run_one(env, m, out):
        started.wait(2.0)
        raise KeyboardInterrupt()

    monkeypatch.setattr(campaign, "prefetch", slow_prefetch)
    monkeypatch.setattr(campaign, "run_one", interrupt_run_one)
    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        campaign.run_all(env, models, tmp_path / "sigint_out", prefetch_next=True, keep_order=True)
    elapsed = time.monotonic() - t0
    release.set()
    assert elapsed < 1.0


def test_pr_t2_sol_r4_p1_hf_prune_race_and_bundle_unrecorded_heavy_and_legacy_ttl(tmp_path, monkeypatch):
    """PR-T2 Sol R4 P1-1, P1-2, P1-4, P1-7, P2-2:
    - P1-1: HF pruning carries expected fingerprint + ledger CAS into locked verified deletion so a
      revision downloaded after screening is never deleted.
    - P1-2: Bundle pruning never unlinks heavy files absent from allowed_identities.
    - P1-4: Advancing refs/main for a second revision preserves an earlier profile's unresolved failure.
    - P1-7: Legacy TTL guard has zero positive slack (mtime 100.5 > failed_at 100.0 is NOT evicted).
    - P2-2: Nested failed bundles do not double-count heavy bytes toward budget."""
    # P1-1: Inject a brand-new revision right after screening before delete_checkpoint executes.
    from unittest.mock import patch
    hub = tmp_path / "hub_race"
    old_snap = hub / "models--org--race" / "snapshots" / "rev1" / "weights.bin"
    old_snap.parent.mkdir(parents=True)
    old_snap.write_bytes(b"1" * 4096)
    retention.record_failed_checkpoint(hub, "org/race", profile="p1", now=100.0)

    real_del = retention.delete_checkpoint
    injected = {"done": False}

    def inject_before_delete(hub_cache, repo_id, **kwargs):
        if not injected["done"] and repo_id == "org/race":
            injected["done"] = True
            new_snap = hub / "models--org--race" / "snapshots" / "rev2" / "weights.bin"
            new_snap.parent.mkdir(parents=True)
            new_snap.write_bytes(b"2" * 4096)
        return real_del(hub_cache, repo_id, **kwargs)

    with patch.object(retention, "delete_checkpoint", side_effect=inject_before_delete):
        res = retention.prune_failed_checkpoints(hub, ["org/race"], budget_bytes=0)
    assert res["evicted"] == []
    assert (hub / "models--org--race" / "snapshots" / "rev2" / "weights.bin").is_file()
    assert old_snap.is_file()

    # P1-2: Bundle pruning never unlinks a heavy file absent from allowed_identities.
    broot = tmp_path / "bundles_unrecorded"
    bdir = broot / "model-a"
    bdir.mkdir(parents=True)
    old_eng = bdir / "old.engine"
    old_eng.write_bytes(b"O" * 1024)
    retention.record_failed_bundle(broot, "model-a", profile="p1", now=100.0)
    new_eng = bdir / "added_after_screen.engine"

    real_evict = retention._evict_heavy_bundle_files

    def add_new_engine_before_evict(directory, *args, **kwargs):
        new_eng.write_bytes(b"N" * 1024)
        return real_evict(directory, *args, **kwargs)

    with patch.object(retention, "_evict_heavy_bundle_files", side_effect=add_new_engine_before_evict):
        res_b = retention.prune_failed_bundles(broot, ["model-a"], budget_bytes=0)
    assert res_b["evicted"] == ["model-a"]
    assert not old_eng.exists()
    assert new_eng.is_file()

    # P1-4: Advancing refs/main for rev2 must NOT drop prof-a's unresolved failure on rev1.
    hub_ref = tmp_path / "hub_refs"
    repo_dir = hub_ref / "models--org--refs"
    (repo_dir / "snapshots" / "rev1").mkdir(parents=True)
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "snapshots" / "rev1" / "weights.bin").write_bytes(b"A" * 2048)
    (repo_dir / "refs" / "main").write_text("rev1\n")
    retention.record_failed_checkpoint(hub_ref, "org/refs", profile="prof-a", now=100.0)
    # Second profile downloads rev2 and updates refs/main.
    (repo_dir / "snapshots" / "rev2").mkdir(parents=True)
    (repo_dir / "snapshots" / "rev2" / "weights.bin").write_bytes(b"B" * 2048)
    (repo_dir / "refs" / "main").write_text("rev2-updated\n")
    retention.record_failed_checkpoint(hub_ref, "org/refs", profile="prof-b", now=200.0)
    # Clearing prof-b must retain prof-a's pin on the repo.
    retention.clear_failed_checkpoint(hub_ref, "org/refs", profile="prof-b")
    assert retention.is_failed_checkpoint(hub_ref, "org/refs")

    # P1-7: Legacy TTL guard rejects mtime 100.5 under fingerprintless failure at 100.0 (zero slack).
    hub_ttl = tmp_path / "hub_legacy_ttl"
    w = hub_ttl / "models--org--ttl" / "snapshots" / "s1" / "weights.bin"
    w.parent.mkdir(parents=True)
    w.write_bytes(b"X" * 1024)
    os.utime(w, (100.5, 100.5))
    os.utime(w.parent, (100.5, 100.5))
    os.utime(hub_ttl / "models--org--ttl", (100.5, 100.5))
    (hub_ttl / retention.FAILED_CHECKPOINTS_LEDGER).write_text(
        json.dumps({"org/ttl": {"failed_at": 100.0, "profile": "old", "profiles": ["old"]}})
    )
    res_ttl = retention.prune_failed_checkpoints(hub_ttl, [], ttl_seconds=10.0, now=1000.0)
    assert res_ttl["evicted"] == []
    assert w.is_file()

    # P2-2: Nested failed bundles (parent: 1B + nested child: 5B = 6B total) stay within 6B budget.
    broot_nest = tmp_path / "bundles_nested"
    (broot_nest / "parent" / "child").mkdir(parents=True)
    (broot_nest / "parent" / "a.engine").write_bytes(b"x")
    (broot_nest / "parent" / "child" / "b.engine").write_bytes(b"y" * 5)
    res_nest = retention.prune_failed_bundles(broot_nest, ["parent", "parent/child"], budget_bytes=6)
    assert res_nest["evicted"] == []
    assert (broot_nest / "parent" / "a.engine").is_file()
    assert (broot_nest / "parent" / "child" / "b.engine").is_file()


def test_pr_t2_sol_r4_p1_older_pass_prefetch_launch_interrupted_qual_and_sigint_prefetch(tmp_path, monkeypatch):
    """PR-T2 Sol R4 P1-3, P1-5, P1-6, P2-1:
    - P1-3: An older skipped pass never clears a newer failure in the ledger.
    - P1-5: Failed prefetch subprocess launch leaves checkpoints untouched (not evicted).
    - P1-6: Interrupted qualification after build.json(checkpoint_touched=False) does not claim HF repos.
    - P2-1: SIGINT during foreground bundles.prefetch kills the separate-session child process."""
    import signal
    import subprocess
    import sys
    import threading
    from trtmc_aiperf_qual import bundles

    # P1-3: Older skipped pass (mtime 100) must NOT clear newer failure (failed_at 200).
    hub = tmp_path / "hub_p1_3"
    ckpt = hub / "models--org--shared" / "snapshots" / "rev1" / "weights.bin"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"W" * 1024)
    retention.record_failed_checkpoint(hub, "org/shared", profile="prof-x", now=200.0)

    out_root = tmp_path / "out_p1_3"
    (out_root / "prof-x").mkdir(parents=True)
    (out_root / "prof-x" / campaign.RUN_KEY).write_text("key-prof-x\n")
    rep = out_root / "prof-x" / "report.json"
    rep.write_text(json.dumps({"verdict": {"category": "pass"}}))
    os.utime(rep, (100.0, 100.0))

    models = [{"model": "prof-x", "candidate": {"checkpoint": "org/shared"}, "reference": {"model": "org/shared"}}]
    monkeypatch.setattr(campaign, "_probe_capacity", lambda env, m: (None, None))
    monkeypatch.setattr(campaign, "_missing_family_dsos", lambda env, m: [])
    monkeypatch.setattr(campaign, "run_key", lambda env, m: f"key-{m['model']}")
    env = Environment({"hf_hub_cache": str(hub), "retention": {"hf_cache": "delete_unused"}})
    recs = campaign.run_all(env, models, out_root, prefetch_next=False, keep_order=True)
    assert recs[0]["status"] == "skipped"
    assert retention.is_failed_checkpoint(hub, "org/shared")
    assert ckpt.is_file()

    # P1-5: Invalid serve_python causes prefetch Popen to fail before launching -> untouched!
    hub5 = tmp_path / "hub_p1_5"
    ckpt5 = hub5 / "models--org--untouched" / "snapshots" / "rev1" / "weights.bin"
    ckpt5.parent.mkdir(parents=True)
    ckpt5.write_bytes(b"U" * 1024)
    env5 = Environment({
        "repo": str(tmp_path),
        "serve_python": str(tmp_path / "no-such-python"),
        "hf_hub_cache": str(hub5),
        "retention": {"bundle": "retain", "hf_cache": "delete_unused", "failed_hf_budget_bytes": 0},
    })
    model5 = {
        "model": "m5",
        "candidate": {"checkpoint": "org/untouched"},
        "reference": {"model": "org/untouched"},
    }
    monkeypatch.setattr(campaign, "reference_python", lambda e, m: str(tmp_path / "no-such-python"))
    monkeypatch.setattr(campaign, "warm_selections", lambda e, m: None)
    rec5 = campaign.run_one(env5, model5, tmp_path / "out_p1_5")
    assert rec5["category"] == "build-failed"
    assert rec5["checkpoint_touched"] is False
    assert rec5["touched_checkpoints"] == []
    assert ckpt5.is_file()
    assert not retention.is_failed_checkpoint(hub5, "org/untouched")

    # P1-6: Interrupted qualification after build.json(status="built", checkpoint_touched=False) + report.json
    # (no retention.json) must preserve checkpoint_touched=False on resume.
    out6 = tmp_path / "out_p1_6"
    out6.mkdir()
    (out6 / "build.json").write_text(json.dumps({
        "status": "built", "checkpoint_touched": False, "touched_checkpoints": [],
    }))
    (out6 / "report.json").write_text(json.dumps({"verdict": {"category": "smoke-fail"}}))
    ev6 = campaign._finished_failure_evidence(out6, "smoke-fail")
    assert ev6["owns_checkpoint"] is False
    assert ev6["touched_checkpoints"] == []

    # P2-1: Real SIGINT during foreground bundles.prefetch kills the spawned child process.
    spawned: list[subprocess.Popen] = []
    real_popen = bundles.subprocess.Popen

    def sleeping_popen(cmd, *args, **kwargs):
        p = real_popen([sys.executable, "-c", "import time; time.sleep(30)"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        spawned.append(p)
        return p

    monkeypatch.setattr(bundles.subprocess, "Popen", sleeping_popen)
    prev_handler = signal.getsignal(signal.SIGINT)
    timer = threading.Timer(0.15, lambda: os.kill(os.getpid(), signal.SIGINT))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            bundles.prefetch(
                Environment({"repo": str(tmp_path), "serve_python": sys.executable}),
                {"model": "m-sigint", "candidate": {"checkpoint": "org/sigint"}, "reference": {"model": "org/sigint"}},
            )
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, prev_handler)
    assert len(spawned) == 1
    assert spawned[0].poll() is not None, "foreground prefetch child leaked after SIGINT"


def test_pr_3986_review_fixes_checkpoint_tracking_dso_receipt_and_no_backdate(tmp_path):
    """CodeRabbit review fixes: note_checkpoint_repo_touched exists & records repos,
    early DSO failure build.json persists bundle_built/bundle_touched=False, and
    replaying an older saved failure never backdates a newer failure timestamp."""
    # 1. note_checkpoint_repo_touched works both outside and inside tracking context.
    retention.note_checkpoint_repo_touched("org/outside-noop")
    touched: set[str] = set()
    with retention.track_touched_checkpoint_repos(touched):
        retention.note_checkpoint_repo_touched("org/tokenizer-repo", revision="abc")
        retention.note_checkpoint_repo_touched(str(tmp_path))
    assert touched == {"org/tokenizer-repo"}

    # 2. Replaying an older saved failure (now=100) must not backdate a newer failure (now=300).
    bundles_root = tmp_path / "bundles"
    bdir = bundles_root / "m-ts"
    bdir.mkdir(parents=True)
    (bdir / "model.engine").write_bytes(b"E" * 4096)
    retention.record_failed_bundle(bundles_root, "m-ts", profile="p1", now=300.0, built=True)
    retention.record_failed_bundle(
        bundles_root, "m-ts", profile="p1", now=100.0, built=True, preserve_existing=True
    )
    # A saved pass at t=200 must NOT clear the newer t=300 failure.
    assert retention.clear_failed_bundle(bundles_root, "m-ts", profile="p1", cleared_at=200.0) is False

    hf_cache = tmp_path / "hf"
    snap = hf_cache / "models--org--m-ts" / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "weights.safetensors").write_bytes(b"W" * 4096)
    retention.record_failed_checkpoint(hf_cache, "org/m-ts", profile="p1", now=300.0)
    retention.record_failed_checkpoint(
        hf_cache, "org/m-ts", profile="p1", now=100.0, preserve_existing=True
    )
    assert retention.clear_failed_checkpoint(hf_cache, "org/m-ts", profile="p1", cleared_at=200.0) is False

    # 3. Early missing-DSO build.json carries bundle_built=False and bundle_touched=False.
    repo = tmp_path / "repo"
    (repo / "families" / "opt").mkdir(parents=True)
    (repo / "families" / "opt" / "CMakeLists.txt").write_text("add_library(trtmc_family_opt SHARED foo.cpp)\n")
    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    out = tmp_path / "run-dso"
    out.mkdir()
    env = Environment({"repo": str(repo), "runtime_root": str(runtime_root), "bundle_root": str(bundles_root)})
    model = {
        "model": "opt-dso",
        "family": "opt",
        "task": "text_continuation",
        "operation": "generate",
        "candidate": {"bundle": "m-ts/model.bundle", "checkpoint": "org/m-ts"},
        "reference": {"backend": "reference", "model": "org/m-ts"},
    }
    res = campaign.run_one(env, model, out)
    assert res["category"] == "build-failed"
    saved = json.loads((out / "build.json").read_text())
    assert saved["bundle_built"] is False
    assert saved["bundle_touched"] is False
    ev = campaign._finished_failure_evidence(out, "build-failed")
    assert ev["bundle_built"] is False
    assert ev["bundle_touched"] is False
