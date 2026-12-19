# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for base env alignment, layoutlmv2 build_isolation, registry parity, and skill updates."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from trtmc_aiperf_qual import cli, models, preflight
from trtmc_aiperf_qual.config import Environment
from trtmc_perf_serving.backends.reference.registry import (
    ADAPTER_CAPABILITIES,
    NO_GENERIC_TASKS,
    supported_operations,
)


REPO_ROOT = Path(__file__).resolve().parents[3]


def test_models_consumes_authoritative_generic_adapter_registry():
    assert models.HF_OPERATIONS == set(supported_operations())
    assert models.NO_GENERIC_TASKS == set(NO_GENERIC_TASKS)
    assert ADAPTER_CAPABILITIES["generate_audio"]["text_sources"] == ("prompt",)


def test_registry_and_models_import_without_torch_in_isolated_ci_env(tmp_path):
    # Also place a shadow legacy trtmc_perf_serving package earlier on PYTHONPATH that fails on import torch
    # and lacks registry.py to confirm models.py prefers the checkout registry directly.
    legacy_pkg = tmp_path / "legacy_site" / "trtmc_perf_serving" / "backends" / "reference"
    legacy_pkg.mkdir(parents=True)
    (tmp_path / "legacy_site" / "trtmc_perf_serving" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "legacy_site" / "trtmc_perf_serving" / "backends" / "__init__.py").write_text("", encoding="utf-8")
    (legacy_pkg / "__init__.py").write_text("import torch\n", encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([
        str(tmp_path / "legacy_site"),
        str(REPO_ROOT / "apps/aiperf_qual"),
        str(REPO_ROOT / "apps/aiperf_qual/plugins"),
        str(REPO_ROOT / "core/builder"),
        str(REPO_ROOT / "apps/benchmark"),
        str(REPO_ROOT),
    ])
    probe = (
        "import importlib.abc, sys\n"
        "class _BlockTorch(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'torch' or name.startswith('torch.'):\n"
        "            raise ModuleNotFoundError('torch blocked in isolated CI')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockTorch())\n"
        "from trtmc_aiperf_qual import models\n"
        "assert 'generate' in models.HF_OPERATIONS\n"
        "assert 'audio_text_to_text' in models.NO_GENERIC_TASKS\n"
        "assert 'video_text_to_text' in models.NO_GENERIC_TASKS\n"
        "assert 'torch' not in sys.modules\n"
    )
    result = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_multimodal_audio_and_video_tasks_require_family_adapter():
    environment = Environment({"repo": str(REPO_ROOT), "bundle_root": "/tmp/bundles"})
    for unsupported_profile in (
        "music-flamingo-2601",
        "video-llava-7b-video-bf16",
        "video-llava-7b-image-video-bf16",
        "kandinsky6-lite-distill-5s",
    ):
        resolved = models.resolve_model(unsupported_profile, environment)
        assert resolved["reference"]["backend"] == "unsupported", unsupported_profile
    for adapter_profile in ("qwen2-audio-7b-instruct", "llava-next-video-7b", "pika-h3-flex"):
        resolved = models.resolve_model(adapter_profile, environment)
        assert resolved["reference"]["backend"] == "reference", adapter_profile
        assert resolved["reference"].get("adapter")


def test_layoutlmv2_declares_build_isolation_false():
    environment = Environment({"repo": str(REPO_ROOT), "bundle_root": "/tmp/bundles"})
    for profile_name in ("layoutlmv2-base-uncased", "layoutlmv2-base-uncased-fp16"):
        resolved = models.resolve_model(profile_name, environment)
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

    # Recommended package probe timeout converts into a diagnostic warning without aborting doctor.
    def fake_run_timeout(cmd, **_kwargs):
        if any(pkg in cmd for pkg in preflight.RECOMMENDED_SERVE_PACKAGES):
            raise subprocess.TimeoutExpired(cmd, 300)
        return fake_run(cmd, **_kwargs)

    monkeypatch.setattr(preflight.subprocess, "run", fake_run_timeout)
    checks_to = preflight.check_serving(Environment({"repo": str(tmp_path), "serve_python": sys.executable}))
    assert checks_to["serve_packages"] == "ok"
    assert checks_to["serve_recommended_packages"].startswith("ok (probe warning: ")
    assert "timed out" in checks_to["serve_recommended_packages"]
    assert preflight.problems(checks_to) == []


def test_transform_model_skill_documents_valid_qualification_commands(monkeypatch):
    skill_text = (REPO_ROOT / "plugins/trtmc-agent-skills/skills/transform-model/SKILL.md").read_text(encoding="utf-8")
    assert "build_isolation: false" in skill_text
    assert "apps/aiperf_qual/setup.sh" in skill_text
    commands = [
        line.strip()
        for line in skill_text.splitlines()
        if "-m trtmc_aiperf_qual " in line.strip()
    ]
    assert len(commands) >= 3

    class _Parsed(Exception):
        def __init__(self, namespace: argparse.Namespace) -> None:
            self.namespace = namespace

    real_parse_args = argparse.ArgumentParser.parse_args

    def _capture_parse(self, args=None, namespace=None):
        parsed = real_parse_args(self, args=args, namespace=namespace)
        raise _Parsed(parsed)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _capture_parse)
    parsed_subcommands = []
    for raw in commands:
        parts = shlex.split(raw)
        assert parts[0].startswith("PYTHONPATH=")
        doc_pythonpath = parts[0].split("=", 1)[1]
        for entry in doc_pythonpath.split(os.pathsep):
            assert (REPO_ROOT / entry).exists(), f"missing PYTHONPATH entry: {entry}"
        assert parts[1] in {"python3", "$QUAL_PYTHON"}
        assert parts[2:4] == ["-m", "trtmc_aiperf_qual"]
        sub_tokens = [
            tok.replace("$ENV", "env.yaml").replace("$PROFILE", "opt-125m")
            for tok in parts[4:]
        ]
        # Verify the documented module launcher executes cleanly in a fresh subprocess.
        env = dict(os.environ)
        env["PYTHONPATH"] = doc_pythonpath
        proc = subprocess.run(
            [sys.executable, "-m", "trtmc_aiperf_qual", sub_tokens[0], "--help"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{raw} --help failed: {proc.stderr}"
        assert "usage:" in proc.stdout.lower()
        try:
            cli.main(sub_tokens)
        except _Parsed as captured:
            parsed_subcommands.append(captured.namespace.command)
    assert {"doctor", "plan", "run"}.issubset(set(parsed_subcommands))
