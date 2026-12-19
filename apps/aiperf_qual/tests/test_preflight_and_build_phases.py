# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from trtmc_aiperf_qual import absolute, bundles, campaign, preflight, report_html
from trtmc_aiperf_qual.config import Environment


@pytest.mark.parametrize(
    ("reason", "log", "expected"),
    [
        ("cannot materialize checkpoint 'org/m': 401 Client Error", "", "asset_fetch"),
        ("GatedRepoError: access denied", "", "asset_fetch"),
        ("[ref_env_install] pip install failed (exit 1)", "ResolutionImpossible", "ref_env_install"),
        ("reference environment for demo failed", "No matching distribution found", "ref_env_install"),
        ("[reference_prepare] prepare_voicebench.py failed", "", "reference_prepare"),
        ("prepared model directory is missing: /tmp/env/trtmc-reference/model", "", "reference_prepare"),
        ("missing family runtime DSO for qwen2: libtrtmc_model_qwen2.so", "", "family_dso_build"),
        ("", "dlopen: libtrtmc_model_foo.so: cannot open shared object file", "family_dso_build"),
        ("benchmark capacity planning: no benchmark requests", "", "support_resolution"),
        ("", "ValueError: Unrecognized configuration class for model_type", "support_resolution"),
        ("cannot inspect bundle /tmp/m.bundle: corrupt header", "", "bundle_inspect"),
        ("bundle checkpoint mismatch for /tmp/m.bundle", "", "bundle_inspect"),
        ("worker exited 1 without worker-result.json", "", "worker_load"),
        ("trtmc_benchmark_worker failed: load_task", "", "worker_load"),
        ("bundle build for demo failed with exit code 1", "Myelin internal error", "engine_build"),
        ("build timed out after 10800 s", "", "engine_build"),
    ],
)
def test_classify_build_phase_covers_all_eight_phases(reason, log, expected):
    assert set(bundles.BUILD_PHASES) == {
        "asset_fetch",
        "ref_env_install",
        "reference_prepare",
        "family_dso_build",
        "support_resolution",
        "engine_build",
        "bundle_inspect",
        "worker_load",
    }
    assert bundles.classify_build_phase(reason, log) == expected


def test_expected_family_dsos_parses_cmake_shared_targets(tmp_path):
    fam_cmake = tmp_path / "families" / "demo_fam" / "runtime" / "CMakeLists.txt"
    fam_cmake.parent.mkdir(parents=True)
    fam_cmake.write_text(
        "add_library(trtmc_demo_obj OBJECT helper.cpp)\n"
        "add_library(trtmc_model_demo_fam SHARED plugin.cpp)\n"
    )
    assert bundles.expected_family_dsos(tmp_path, "demo_fam") == ["libtrtmc_model_demo_fam.so"]

    repo_root = Path(__file__).resolve().parents[3]
    assert "libtrtmc_model_vit.so" in bundles.expected_family_dsos(repo_root, "vit")


def test_run_one_fails_fast_with_family_dso_build_phase_and_html_surfaces_it(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    cmake = repo / "families" / "demo_fam" / "runtime" / "CMakeLists.txt"
    cmake.parent.mkdir(parents=True)
    cmake.write_text("add_library(trtmc_model_demo_fam SHARED plugin.cpp)\n")

    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    # Populate runtime_root with another TRTMC DSO so it is recognized as a real runtime build root.
    (runtime_root / "libtrtmc_backend_trt.so").write_bytes(b"ELF")

    env = Environment({
        "repo": str(repo),
        "runtime_root": str(runtime_root),
        "bundle_root": str(tmp_path / "bundles"),
        "serve_python": sys.executable,
    })
    model = {
        "model": "demo-fp16",
        "catalog_profile": "demo-fp16",
        "family": "demo_fam",
        "task": "text_generation",
        "operation": "generate",
        "candidate": {"bundle": "demo-fp16/demo-fp16.bundle", "checkpoint": "org/demo"},
        "reference": {"backend": "reference", "model": "org/demo"},
    }
    monkeypatch.setattr(campaign, "_probe_capacity", lambda *a, **k: (None, None))
    monkeypatch.setattr(campaign.gold_metrics, "preflight_code_sandbox", lambda *a, **k: None)
    monkeypatch.setattr(campaign, "run_key", lambda *a, **k: "k1")
    monkeypatch.setattr(campaign, "warm_selections", lambda *a, **k: None)

    def should_not_build(*a, **k):
        raise AssertionError("ensure_bundle must not run when family DSO is missing")

    monkeypatch.setattr(bundles, "ensure_bundle", should_not_build)

    out = tmp_path / "out" / "demo-fp16"
    record = campaign.run_one(env, model, out)
    assert record["category"] == "build-failed"
    assert record["build_phase"] == "family_dso_build"
    assert "libtrtmc_model_demo_fam.so" in record["reason"]

    build_json = json.loads((out / "build.json").read_text())
    assert build_json["build_phase"] == "family_dso_build"

    row = campaign._row(out)
    assert row is not None
    assert row["category"] == "build-failed"
    assert row["build_phase"] == "family_dso_build"
    assert report_html._issue("demo-fp16", row, "white") == "build failed (family_dso_build)"


def test_preflight_ref_env_compat_blocks_unprepared_ref_env_never_reports_pass(tmp_path):
    env = Environment({"repo": str(tmp_path), "serve_python": sys.executable})
    model = {
        "model": "custom-env-model",
        "catalog_profile": "custom-env-model",
        "family": "custom",
        "task": "text_generation",
        "operation": "generate",
        "candidate": {"checkpoint": "org/m"},
        "reference": {"backend": "reference", "model": "org/m", "requirements": "families/custom/requirements.txt"},
    }
    res = preflight.check_reference_env_compat(env, model, prepare_env=False)
    assert res["status"] == "blocked"
    assert res["interpreter_kind"] == "unprepared_ref_env"
    assert res["errors"]


def test_preflight_ref_env_compat_runs_inside_real_interpreter_and_catches_import_and_chat_template(tmp_path):
    repo = tmp_path / "repo"
    fam_ref = repo / "families" / "broken_fam" / "reference"
    fam_ref.mkdir(parents=True)
    (fam_ref / "inputs.py").write_text("import nonexistent_pkg_for_preflight_test\n")

    env = Environment({"repo": str(repo), "serve_python": sys.executable})
    model = {
        "model": "broken-inputs",
        "catalog_profile": "broken-inputs",
        "family": "broken_fam",
        "task": "text_generation",
        "operation": "generate",
        "candidate": {"checkpoint": None},
        "reference": {"backend": "unsupported"},
    }
    res = preflight.check_reference_env_compat(env, model, python=sys.executable)
    assert res["status"] == "fail"
    assert "reference_inputs" in res["checks"]
    assert res["checks"]["reference_inputs"].startswith("fail: ModuleNotFoundError")

    # Fix inputs.py and verify it passes cleanly in the same interpreter.
    (fam_ref / "inputs.py").write_text("READY = True\n")
    ok = preflight.check_reference_env_compat(env, model, python=sys.executable)
    assert ok["status"] == "pass"
    assert ok["checks"]["reference_inputs"] == "ok"


def test_preflight_dataset_plan_catches_zero_sample_filter_and_dataset_errors(tmp_path, monkeypatch):
    env = Environment({"repo": str(tmp_path)})
    model = {
        "model": "tiny-seq-llm",
        "catalog_profile": "tiny-seq-llm",
        "family": "ctrl",
        "task": "text_generation",
        "candidate": {"max_sequence_length": 32},
        "absolute": [
            {"suite": "mmlu-0shot", "plugin": "mmlu"},
            {"suite": "broken-suite", "metric": "bleu"},
        ],
    }

    def fake_plan(environment, mdl, item):
        if item["suite"] == "mmlu-0shot":
            return []  # 32-token bundle filters out every MMLU question
        raise KeyError("source_text")

    monkeypatch.setattr(absolute, "plan", fake_plan)
    res = preflight.check_dataset_plan(env, model)
    assert res["status"] == "fail"
    assert len(res["suites"]) == 2
    assert res["suites"][0]["suite"] == "mmlu-0shot"
    assert res["suites"][0]["effective_samples"] == 0
    assert res["suites"][0]["status"] == "fail"
    assert res["suites"][1]["suite"] == "broken-suite"
    assert "KeyError" in res["suites"][1]["error"]

    # Non-empty plan passes cleanly.
    monkeypatch.setattr(absolute, "plan", lambda *a, **k: [{"sample_id": "s1", "request": {"prompt": "hi"}}])
    ok = preflight.check_dataset_plan(env, model)
    assert ok["status"] == "pass"
    assert all(s["effective_samples"] == 1 for s in ok["suites"])


def test_preflight_model_combines_dso_ref_compat_and_dataset_plan(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    cmake = repo / "families" / "ok_fam" / "runtime" / "CMakeLists.txt"
    cmake.parent.mkdir(parents=True)
    cmake.write_text("add_library(trtmc_model_ok_fam SHARED plugin.cpp)\n")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "libtrtmc_model_ok_fam.so").write_bytes(b"ELF")

    env = Environment({"repo": str(repo), "runtime_root": str(runtime), "serve_python": sys.executable})
    model = {
        "model": "ok-model",
        "catalog_profile": "ok-model",
        "family": "ok_fam",
        "task": "text_generation",
        "operation": "generate",
        "candidate": {"max_sequence_length": 2048},
        "reference": {"backend": "unsupported"},
        "absolute": [{"suite": "mmlu-0shot"}],
    }
    monkeypatch.setattr(absolute, "plan", lambda *a, **k: [{"sample_id": "1", "request": {"prompt": "Q"}}])
    report = preflight.preflight_model(env, model, python=sys.executable)
    assert report["status"] == "pass"
    assert report["checks"]["family_dso"]["status"] == "pass"
    assert report["checks"]["ref_env_compat"]["status"] == "pass"
    assert report["checks"]["dataset_plan"]["status"] == "pass"
    assert report["problems"] == []

    # Skipping datasets on a model with configured absolute suites reports "partial", never "pass".
    partial = preflight.preflight_model(env, model, python=sys.executable, check_datasets=False)
    assert partial["status"] == "partial"
    assert partial["skipped_checks"] == ["dataset_plan"]
    assert partial["checks"]["dataset_plan"]["status"] == "skipped"
