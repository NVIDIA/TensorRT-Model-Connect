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
    for fam, optional_lib in (
        ("jamba", "libjamba_test_backend.so"),
        ("mt5", "libmt5_task_test_backend.so"),
        ("hstu", "libhstu_triton.so"),
    ):
        dsos = bundles.expected_family_dsos(repo_root, fam)
        assert optional_lib not in dsos
        assert all(name.startswith("libtrtmc_model_") for name in dsos)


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


def test_diagnostic_artifact_tails_ignores_symlinks_and_out_of_root_logs(tmp_path):
    allowed = tmp_path / "out"
    allowed.mkdir()
    outside = tmp_path / "secret.log"
    outside.write_text("secret data")

    sym = allowed / "build.log"
    sym.symlink_to(outside)
    assert bundles._diagnostic_artifact_tails({"artifacts": {"stderr": str(sym)}}, allowed_roots=[allowed]) == ""
    assert bundles._diagnostic_artifact_tails({"artifacts": {"stderr": str(outside)}}, allowed_roots=[allowed]) == ""

    real = allowed / "real.log"
    real.write_text("ok log")
    assert bundles._diagnostic_artifact_tails({"artifacts": {"stderr": str(real)}}, allowed_roots=[allowed]) == "ok log"


def test_expected_family_dsos_handles_multiline_cmake_and_ignores_comments(tmp_path):
    fam_cmake = tmp_path / "families" / "multi_fam" / "runtime" / "CMakeLists.txt"
    fam_cmake.parent.mkdir(parents=True)
    fam_cmake.write_text(
        "# add_library(trtmc_model_commented SHARED nope.cpp)\n"
        "add_library(\n"
        "    trtmc_model_multi_fam\n"
        "    SHARED\n"
        "    plugin.cpp\n"
        ")\n"
    )
    assert bundles.expected_family_dsos(tmp_path, "multi_fam") == ["libtrtmc_model_multi_fam.so"]


def test_run_one_missing_dso_skips_run_key_and_warm_selections_and_allows_resume_when_built(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    cmake = repo / "families" / "demo_fam" / "runtime" / "CMakeLists.txt"
    cmake.parent.mkdir(parents=True)
    cmake.write_text("add_library(trtmc_model_demo_fam SHARED plugin.cpp)\n")
    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    (runtime_root / "libtrtmc_backend_trt.so").write_bytes(b"ELF")

    env = Environment({
        "repo": str(repo),
        "runtime_root": str(runtime_root),
        "bundle_root": str(tmp_path / "bundles"),
        "serve_python": sys.executable,
    })
    model = {
        "model": "demo-fp16",
        "family": "demo_fam",
        "task": "text_generation",
        "candidate": {"bundle": "demo-fp16/demo-fp16.bundle", "checkpoint": "org/demo"},
        "reference": {"backend": "reference", "model": "org/demo"},
    }
    monkeypatch.setattr(campaign, "_probe_capacity", lambda *a, **k: (None, None))
    monkeypatch.setattr(campaign.gold_metrics, "preflight_code_sandbox", lambda *a, **k: None)

    def must_not_call(*a, **k):
        raise AssertionError("must not invoke run_key or warm_selections when family DSO is missing")

    monkeypatch.setattr(campaign, "run_key", must_not_call)
    monkeypatch.setattr(campaign, "warm_selections", must_not_call)

    out_root = tmp_path / "out"
    recs = campaign.run_all(env, [model], out_root, prefetch_next=False, keep_order=True)
    assert recs[0]["category"] == "build-failed"
    assert recs[0]["build_phase"] == "family_dso_build"

    # Once the missing DSO is built, resuming run_all must NOT skip the profile as finished.
    (runtime_root / "libtrtmc_model_demo_fam.so").write_bytes(b"ELF")
    monkeypatch.setattr(campaign, "run_key", lambda *a, **k: "real-run-key")
    ran = []

    def fake_run_one(e, m, o):
        ran.append(m["model"])
        return {"profile": m["model"], "category": "pass", "bundle_touched": True}

    monkeypatch.setattr(campaign, "run_one", fake_run_one)
    resumed = campaign.run_all(env, [model], out_root, prefetch_next=False, keep_order=True)
    assert ran == ["demo-fp16"]
    assert resumed[0]["category"] == "pass"


def test_report_worker_load_failure_phase_extracted_into_campaign_row_and_html(tmp_path):
    profile_dir = tmp_path / "opt-125m"
    profile_dir.mkdir()
    report = {
        "task": "text_generation",
        "verdict": {"category": "error"},
        "errors": {"candidate": "trtmc_benchmark_worker failed during load_task: missing tokenizer.json"},
    }
    (profile_dir / "report.json").write_text(json.dumps(report))
    row = campaign._row(profile_dir)
    assert row is not None
    assert row["failure_phase"] == "worker_load"
    assert report_html._issue("opt-125m", row, "white") == "run error (worker_load)"


def test_preflight_passes_ref_python_for_family_inputs_and_handles_model_directory(tmp_path, monkeypatch):
    env = Environment({"repo": str(tmp_path), "serve_python": sys.executable})
    # Missing prepared model_directory fails with reference_prepare phase.
    missing_dir_model = {
        "model": "pp-model",
        "family": "personaplex",
        "task": "audio_to_audio",
        "operation": "generate_audio",
        "candidate": {"checkpoint": "nvidia/personaplex-7b-v1"},
        "reference": {"backend": "reference", "model_directory": "trtmc-reference/personaplex-model"},
    }
    res = preflight.check_reference_env_compat(env, missing_dir_model, python=sys.executable)
    assert res["status"] == "fail"
    assert res["phase"] == "reference_prepare"

    # family_inputs dataset plan receives the resolved ref_python interpreter.
    captured: list[str | None] = []

    def fake_plan(environment, mdl, item, python=None):
        captured.append(python)
        return [{"sample_id": "s1", "request": {"prompt": "hi"}}]

    monkeypatch.setattr(absolute, "plan", fake_plan)
    fi_model = {
        "model": "fi-model",
        "family": "demo",
        "task": "text_generation",
        "operation": "generate",
        "candidate": {"max_sequence_length": 512},
        "reference": {"backend": "unsupported"},
        "absolute": [
            {"suite": "fi-suite", "metric": "exact", "suite_definition": {"source": {"kind": "family_inputs"}}},
        ],
    }
    report = preflight.preflight_model(env, fi_model, python=sys.executable)
    assert report["status"] == "pass"
    assert captured == [sys.executable]

    # When ref_env is blocked (unprepared), family_inputs dataset check reports blocked rather than failing in host python.
    blocked_model = {
        **fi_model,
        "reference": {"backend": "reference", "requirements": "families/demo/requirements.txt"},
    }
    blocked_report = preflight.preflight_model(env, blocked_model, prepare_env=False)
    assert blocked_report["status"] == "blocked"
    assert blocked_report["checks"]["dataset_plan"]["status"] == "blocked"


def test_preflight_catches_missing_adapter_class_and_chat_endpoint_and_online_env(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    adapter = repo / "families" / "no_cls" / "reference" / "adapter.py"
    adapter.parent.mkdir(parents=True)
    adapter.write_text("VALUE = 1\n")  # imports cleanly, but defines no Adapter class

    env = Environment({"repo": str(repo), "serve_python": sys.executable})
    model = {
        "model": "no-adapter-cls",
        "family": "no_cls",
        "task": "text_generation",
        "operation": "generate",
        "candidate": {},
        "reference": {"backend": "reference", "adapter": str(adapter)},
        "absolute": [{"suite": "mmlu-0shot", "endpoint": "chat"}],
    }
    assert preflight._uses_chat_template(model) is True

    res = preflight.check_reference_env_compat(env, model, python=sys.executable)
    assert res["status"] == "fail"
    assert "reference_adapter" in res["checks"]
    assert "Adapter" in res["checks"]["reference_adapter"]

    # Verify offline=False strips HF_HUB_OFFLINE before spawning the probe subprocess.
    seen_env: dict[str, str] = {}
    orig_run = preflight.subprocess.run

    def capture_run(*args, **kwargs):
        seen_env.clear()
        seen_env.update(kwargs.get("env") or {})
        return orig_run(*args, **kwargs)

    monkeypatch.setattr(preflight.subprocess, "run", capture_run)
    preflight.check_reference_env_compat(env, model, python=sys.executable, offline=False)
    assert "HF_HUB_OFFLINE" not in seen_env
    preflight.check_reference_env_compat(env, model, python=sys.executable, offline=True)
    assert seen_env.get("HF_HUB_OFFLINE") == "1"
