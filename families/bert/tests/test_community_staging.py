# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BERT's manifest remains compatible with shared Community staging."""

from __future__ import annotations

from pathlib import Path

from tools import community_gpu_ci


def test_bert_plan_checkpoint_and_environment_consumer(tmp_path: Path) -> None:
    repository = Path(__file__).resolve().parents[3]
    plan = community_gpu_ci.family_plan(repository, "bert")
    assert plan.checkpoints
    raw_staged = []
    for repo_id, requested_revision in plan.checkpoints:
        resolved_revision = requested_revision or "a" * 40
        snapshot = tmp_path / resolved_revision
        snapshot.mkdir()
        (snapshot / "config.json").write_text("{}", encoding="utf-8")
        raw_staged.append(
            {
                "family": plan.family,
                "repo_id": repo_id,
                "requested_revision": requested_revision,
                "resolved_revision": resolved_revision,
                "path": str(snapshot),
            }
        )

    checkpoint_env, cache_dir = community_gpu_ci._resolve_checkpoint_cache(
        {
            "HF_HOME": str(tmp_path / "hf"),
            "HF_HUB_CACHE": str(tmp_path / "shared-cache"),
            "TRTMC_BERT_MODEL_DIR": str(tmp_path / "inherited"),
            "HF_TOKEN": "credential",
        }
    )
    staged = community_gpu_ci._stage_checkpoints((plan,), tuple(raw_staged), cache_dir)
    e2e_env = community_gpu_ci._checkpoint_environment(
        plan.family,
        checkpoint_env,
        {"TRTMC_BERT_MODEL_DIR": staged[0]["path"]},
    )

    assert checkpoint_env["HF_HUB_CACHE"] == str((tmp_path / "shared-cache").resolve())
    assert e2e_env["TRTMC_BERT_MODEL_DIR"] == staged[0]["path"]
    assert "HF_TOKEN" not in e2e_env
    assert Path(e2e_env["TRTMC_BERT_MODEL_DIR"], "config.json").is_file()
    assert staged[0]["resolved_revision"] == (plan.checkpoints[0][1] or "a" * 40)
    assert Path(staged[0]["path"]) == Path(raw_staged[0]["path"])
