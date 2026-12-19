# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for base env alignment, layoutlmv2 build_isolation, registry parity, and skill updates."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from trtmc_aiperf_qual import models, preflight
from trtmc_aiperf_qual.config import Environment
from trtmc_perf_serving.backends.reference import NO_GENERIC_TASKS, supported_operations


REPO_ROOT = Path(__file__).resolve().parents[3]


def test_models_consumes_authoritative_generic_adapter_registry():
    assert models.HF_OPERATIONS == set(supported_operations())
    assert models.NO_GENERIC_TASKS == set(NO_GENERIC_TASKS)


def test_layoutlmv2_declares_build_isolation_false():
    environment = Environment({"repo": str(REPO_ROOT), "bundle_root": "/tmp/bundles"})
    resolved = models.resolve_model("layoutlmv2-base-uncased", environment)
    assert resolved["reference"]["build_isolation"] is False
    assert resolved["reference"]["requirements"] == "families/layoutlmv2/requirements.txt"


def test_perf_serving_requirements_includes_common_runtime_packages():
    req = (REPO_ROOT / "apps/perf_serving/requirements.txt").read_text(encoding="utf-8").lower()
    for pkg in ("sentencepiece", "tiktoken", "librosa", "einops", "protobuf"):
        assert pkg in req


def test_transformers_alignment_diagnostic_reports_match_and_mismatch(tmp_path, monkeypatch):
    assert preflight.check_transformers_alignment("5.2.0", "5.2.0")["status"] == "ok"
    mismatch = preflight.check_transformers_alignment("5.2.0", "5.23.0")
    assert mismatch["status"] == "mismatch"
    assert mismatch["aligned"] is False
    assert preflight.check_transformers_alignment(None, "5.23.0")["status"] == "unknown"

    calls = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        if "-m" in cmd and "platform" in cmd:
            payload = {"fingerprint": {"gpu_arch": "sm100", "packages": {"torch": "2.12.0", "transformers": "5.2.0"}}}
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload) + "\n", stderr="")
        if "conv2d" in " ".join(cmd):
            return subprocess.CompletedProcess(cmd, 0, stdout="90500\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="[]\n", stderr="")

    monkeypatch.setattr(preflight.subprocess, "run", fake_run)
    monkeypatch.setattr(
        preflight,
        "check_transformers_alignment",
        lambda serve_v: {"status": "mismatch", "orchestrator": "5.23.0", "serve": serve_v, "aligned": False},
    )
    checks = preflight.check_serving(Environment({"repo": str(tmp_path), "serve_python": sys.executable}))
    assert checks["serve_packages"] == "ok"
    assert checks["serve_recommended_packages"] == "ok"
    assert "warning: orchestrator transformers==5.23.0 != serve_python transformers==5.2.0" in checks["transformers_alignment"]
    assert preflight.problems(checks) == []


def test_transform_model_skill_documents_qualification_readiness_and_smoke():
    skill_text = (REPO_ROOT / "plugins/trtmc-agent-skills/skills/transform-model/SKILL.md").read_text(encoding="utf-8")
    assert "trtmc-aiperf-qual preflight" in skill_text
    assert "trtmc-aiperf-qual run" in skill_text
    assert "--smoke" in skill_text
    assert "build_isolation: false" in skill_text
