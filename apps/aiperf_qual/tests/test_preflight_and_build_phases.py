# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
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

    real_serving = str(Path(__file__).resolve().parents[3] / "apps" / "perf_serving")
    fake_torch = tmp_path / "fake_torch"
    fake_torch.mkdir()
    (fake_torch / "torch.py").write_text(
        "__version__ = '2.0'\nfloat16 = 'fp16'\nbfloat16 = 'bf16'\nfloat32 = 'fp32'\n"
    )
    env = Environment({
        "repo": str(repo),
        "serve_python": sys.executable,
        "serve_env": {"PYTHONPATH": f"{real_serving}{os.pathsep}{fake_torch}"},
    })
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


def test_diagnostic_artifact_tails_parses_real_benchmark_error_list_schema(tmp_path):
    bench_root = Path(__file__).resolve().parents[3] / "apps" / "benchmark"
    if str(bench_root) not in sys.path:
        sys.path.insert(0, str(bench_root))
    from trtmc_benchmark.types import BenchmarkError

    out = tmp_path / "out"
    out.mkdir()
    stderr_file = out / "child.stderr.log"
    stderr_file.write_text("ValueError: Unrecognized configuration class for model_type foo\n")
    err = BenchmarkError(
        "build failed",
        stage="build",
        domain="model_support",
        code="unsupported_model",
        artifacts=(("stderr", stderr_file),),
    )
    diag = err.command_diagnostic()
    assert isinstance(diag, dict) and isinstance(diag["artifacts"], list)
    tail = bundles._diagnostic_artifact_tails(diag, allowed_roots=[out])
    assert "Unrecognized configuration class" in tail
    assert bundles.classify_build_phase("build failed", tail) == "support_resolution"


def test_worker_startup_timeout_attributes_to_worker_load():
    msg = "worker startup timed out after 900s"
    assert bundles.classify_build_phase(msg, default=None) == "worker_load"
    report = {"verdict": {"category": "error"}, "errors": {"candidate": msg}}
    assert campaign._classify_report_failure_phase(report) == "worker_load"


def test_reference_prepare_timeout_attributes_to_reference_prepare(tmp_path, monkeypatch):
    serving_root = Path(__file__).resolve().parents[3] / "apps" / "perf_serving"
    if str(serving_root) not in sys.path:
        sys.path.insert(0, str(serving_root))
    from trtmc_perf_serving import environments

    prepare_script = tmp_path / "prepare_demo.py"
    prepare_script.write_text("print('prep')\n")

    def fake_run(cmd, *args, **kwargs):
        if str(prepare_script) in [str(c) for c in cmd]:
            raise environments.subprocess.TimeoutExpired(cmd, timeout=10)
        if "-m" in cmd and "venv" in cmd:
            env_dir = Path(cmd[-1])
            (env_dir / "bin").mkdir(parents=True, exist_ok=True)
            (env_dir / "bin" / "python").write_text("#!/bin/sh\n")
            (env_dir / "lib" / "python3.12" / "site-packages").mkdir(parents=True, exist_ok=True)
        return type("Res", (), {"returncode": 0, "stdout": ""})()

    monkeypatch.setattr(environments.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError) as exc_info:
        environments.reference_python(None, tmp_path / "ref-envs", prepare=prepare_script)
    assert "[reference_prepare]" in str(exc_info.value)
    assert bundles.classify_build_phase(str(exc_info.value), default="ref_env_install") == "reference_prepare"


def test_preflight_chat_template_checks_vlm_text_chat_and_nested_suite_request(tmp_path):
    # Nested suite_definition.request.use_chat_template is detected for vision and text suites.
    vlm_vision_model = {
        "model": "qwen3-vl-8b",
        "operation": "generate",
        "absolute": [
            {
                "suite": "mmstar-val-1500",
                "metric": "exact",
                "suite_definition": {
                    "fields": {"prompt": "prompt", "image": "image_path"},
                    "request": {"use_chat_template": True},
                },
            }
        ],
    }
    assert preflight._chat_template_requirements(vlm_vision_model) == (False, True)
    assert preflight._uses_chat_template(vlm_vision_model) is True

    # VLM running text-only chat requires tokenizer.chat_template; processor.chat_template alone must fail.
    fake_site = tmp_path / "fake_site"
    fake_site.mkdir()
    (fake_site / "torch.py").write_text("__version__ = '2.0'\n")
    (fake_site / "transformers.py").write_text(
        "class _Cfg:\n"
        "    model_type = 'gemma3'\n"
        "    vision_config = {}\n"
        "class _Tok:\n"
        "    chat_template = None\n"
        "class _Proc:\n"
        "    chat_template = '{{ messages }}'\n"
        "    tokenizer = _Tok()\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Cfg()\n"
        "class AutoProcessor:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Proc()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Tok()\n"
    )
    env = Environment({"repo": str(tmp_path), "serve_python": sys.executable, "serve_env": {"PYTHONPATH": str(fake_site)}})
    vlm_text_chat_model = {
        "model": "gemma-3-4b-it",
        "family": "gemma3",
        "operation": "generate",
        "candidate": {"checkpoint": "google/gemma-3-4b-it"},
        "reference": {"backend": "reference", "model": "google/gemma-3-4b-it"},
        "absolute": [{"suite": "mmlu-0shot", "endpoint": "chat"}],
    }
    assert preflight._chat_template_requirements(vlm_text_chat_model) == (True, False)
    res = preflight.check_reference_env_compat(env, vlm_text_chat_model, python=sys.executable)
    assert res["status"] == "fail"
    assert res["checks"]["chat_template"].startswith("fail:")


def test_preflight_adapter_import_failure_and_missing_timm_are_not_masked(tmp_path):
    repo = tmp_path / "repo"
    adapter = repo / "families" / "sam3" / "reference" / "adapter.py"
    adapter.parent.mkdir(parents=True)
    adapter.write_text("class Adapter:\n    pass\n")

    # Shadow trtmc_perf_serving with an ImportError simulating missing torch in the serving interpreter.
    broken_site = tmp_path / "broken_site"
    (broken_site / "trtmc_perf_serving" / "backends").mkdir(parents=True)
    (broken_site / "trtmc_perf_serving" / "__init__.py").write_text("")
    (broken_site / "trtmc_perf_serving" / "backends" / "__init__.py").write_text("")
    (broken_site / "trtmc_perf_serving" / "backends" / "reference.py").write_text(
        "raise ModuleNotFoundError(\"No module named 'torch'\")\n"
    )
    (broken_site / "timm.py").write_text("raise ModuleNotFoundError(\"No module named 'timm'\")\n")

    env = Environment({"repo": str(repo), "serve_python": sys.executable, "serve_env": {"PYTHONPATH": str(broken_site)}})
    sam_model = {
        "model": "sam3",
        "family": "sam3",
        "operation": "segment_prompted",
        "candidate": {},
        "reference": {"backend": "reference", "adapter": str(adapter)},
    }
    sam_res = preflight.check_reference_env_compat(env, sam_model, python=sys.executable)
    assert sam_res["status"] == "fail"
    assert "torch" in sam_res["checks"]["reference_adapter"]

    timm_model = {
        "model": "hrnet-w18",
        "family": "hrnet",
        "operation": "classify",
        "candidate": {"checkpoint": "timm/hrnet_w18.ms_aug_in1k"},
        "reference": {"backend": "reference", "model": "timm/hrnet_w18.ms_aug_in1k"},
    }
    timm_res = preflight.check_reference_env_compat(env, timm_model, python=sys.executable)
    assert timm_res["status"] == "fail"
    assert "timm" in timm_res["checks"]


def test_preflight_failed_prepare_env_does_not_repeat_setup_during_dataset_plan(tmp_path, monkeypatch):
    from trtmc_aiperf_qual import services

    calls = 0

    def failing_ref_python(*a, **k):
        nonlocal calls
        calls += 1
        raise RuntimeError("[ref_env_install] pip install failed")

    monkeypatch.setattr(services, "reference_python", failing_ref_python)
    env = Environment({"repo": str(tmp_path), "serve_python": sys.executable})
    model = {
        "model": "dlrmv3-fp32",
        "family": "dlrmv3",
        "task": "recommendation",
        "operation": "regress",
        "candidate": {},
        "reference": {"backend": "reference", "requirements": "families/dlrmv3/requirements.txt"},
        "absolute": [
            {"suite": "dlrm-suite", "metric": "mse", "suite_definition": {"source": {"kind": "family_inputs"}}}
        ],
    }
    report = preflight.preflight_model(env, model, prepare_env=True)
    assert report["status"] == "fail"
    assert calls == 1
    assert report["checks"]["dataset_plan"]["status"] == "fail"


def test_preflight_cli_emits_explicit_exclusion_record_and_nonzero_exit(tmp_path, monkeypatch, capsys):
    from trtmc_aiperf_qual import cli, selection

    env_file = tmp_path / "env.yaml"
    env_file.write_text(f"repo: {tmp_path}\nserve_python: {sys.executable}\n")
    monkeypatch.setattr(
        selection,
        "machine_run_list",
        lambda env, profiles, ignore_exclusions=False: (
            [],
            [{"profile": "mpt-tiny-random-fp32", "task": "text_generation", "reason": "excluded by test", "source": "machine"}],
        ),
    )
    rc = cli.main(["preflight", "--environment", str(env_file), "--profile", "mpt-tiny-random-fp32"])
    out = capsys.readouterr().out.strip().splitlines()
    assert rc == 2
    assert len(out) == 1
    payload = json.loads(out[0])
    assert payload["profile"] == "mpt-tiny-random-fp32"
    assert payload["status"] == "excluded"
    assert payload["category"] == "excluded"


def test_pr_t2_sol_personaplex_missing_candidate_overlay_fails_preflight_and_env_reuse_and_descriptor(tmp_path):
    """PR-T2 Sol P1-4: Missing candidate.model_directory or required overlay files fail preflight, env reuse, and descriptor."""
    from trtmc_perf_serving import environments

    env_dir = tmp_path / "venv"
    py = env_dir / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.symlink_to(sys.executable)

    manifest = tmp_path / "personaplex-7b.json"
    manifest.write_text(json.dumps({"name": "personaplex-7b", "hf_id": "nvidia/personaplex-7b-v1", "testcases": []}))

    model = {
        "model": "personaplex-7b",
        "catalog_profile": "personaplex-7b",
        "family": "personaplex",
        "task": "speech_to_speech",
        "operation": "generate_audio",
        "candidate": {
            "manifest": str(manifest),
            "model_directory": "trtmc-reference/personaplex-model",
            "required_files": ["config.json", "system_prompt.npz", "NATM1.pt"],
        },
        "reference": {
            "backend": "unsupported",
            "options": {
                "system_prompt": "trtmc-reference/personaplex-model/system_prompt.npz",
                "voice_prompt": "trtmc-reference/personaplex-model/NATM1.pt",
            },
        },
    }
    env = Environment({"repo": str(tmp_path), "serve_python": sys.executable})

    # Missing overlay directory -> preflight MUST fail with phase=reference_prepare (not pass!).
    res = preflight.check_reference_env_compat(env, model, python=str(py))
    assert res["status"] == "fail"
    assert res["phase"] == "reference_prepare"
    assert "candidate_model_directory" in res["checks"]

    # Partial overlay missing system_prompt.npz -> preflight, descriptor, and cached env validation all reject it.
    overlay = env_dir / "trtmc-reference" / "personaplex-model"
    overlay.mkdir(parents=True)
    (overlay / "config.json").write_text("{}\n")
    (overlay / "NATM1.pt").write_bytes(b"v")
    res_partial = preflight.check_reference_env_compat(env, model, python=str(py))
    assert res_partial["status"] == "fail"
    assert res_partial["phase"] == "reference_prepare"
    assert "system_prompt.npz" in " ".join(res_partial["errors"])

    with pytest.raises(RuntimeError, match=r"\[reference_prepare\].*system_prompt\.npz"):
        bundles._descriptor(model, tmp_path / "work", str(py))

    assert environments._missing_prepared_paths(env_dir, ["trtmc-reference/personaplex-model/system_prompt.npz"]) == [
        "trtmc-reference/personaplex-model/system_prompt.npz"
    ]

    # Once all required files exist -> preflight and descriptor both succeed.
    (overlay / "system_prompt.npz").write_bytes(b"p")
    res_ok = preflight.check_reference_env_compat(env, model, python=str(py))
    assert res_ok["status"] == "pass"
    assert res_ok["checks"]["candidate_model_directory"].startswith("ok ")
    desc = bundles._descriptor(model, tmp_path / "work2", str(py))
    assert desc is not None and desc.is_file()


def test_pr_t2_sol_default_preflight_reuses_valid_cached_ref_env_without_prepare_env(tmp_path, monkeypatch):
    """PR-T2 Sol P2-5: Default preflight (prepare_env=False) reuses a valid cached ref-env instead of returning blocked."""
    from trtmc_aiperf_qual import services

    env = Environment({
        "repo": str(tmp_path),
        "serve_python": sys.executable,
        "reference_env_root": str(tmp_path / "ref_envs"),
    })
    (tmp_path / "ref_envs").mkdir()
    model = {
        "model": "cached-model",
        "catalog_profile": "cached-model",
        "family": "custom",
        "task": "text_generation",
        "operation": "generate",
        "candidate": {"checkpoint": None},
        "reference": {"backend": "unsupported", "requirements": "families/custom/requirements.txt"},
    }
    monkeypatch.setattr(services, "cached_reference_python", lambda e, m: sys.executable)
    res = preflight.check_reference_env_compat(env, model, prepare_env=False)
    assert res["status"] == "pass"
    assert res["interpreter"] == sys.executable
    assert res["interpreter_kind"] == "cached_ref_env"


def test_pr_t2_sol_reranker_probes_autoprocessor_and_gemma_catalog_chat_template_renders(tmp_path):
    """PR-T2 Sol P2-6 & P2-7: Reranker probes AutoProcessor (matching serving) and catalog testcase chat_template is enforced & rendered."""
    fake_pkg = tmp_path / "fake_site"
    tf_dir = fake_pkg / "transformers"
    tf_dir.mkdir(parents=True)
    (fake_pkg / "torch.py").write_text("__version__ = '2.0'\n")
    (tf_dir / "__init__.py").write_text(
        """
class AutoConfig:
    @staticmethod
    def from_pretrained(model, **kwargs):
        class Cfg:
            model_type = "demo"
        return Cfg()

class AutoProcessor:
    @staticmethod
    def from_pretrained(model, **kwargs):
        if "broken-rerank" in str(model):
            raise RuntimeError("AutoProcessor failed for reranker")
        return object()

class AutoTokenizer:
    @staticmethod
    def from_pretrained(model, **kwargs):
        class Tok:
            chat_template = None if "no-template" in str(model) else "{{ messages }}"
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
                if "bad-render" in str(model):
                    raise ValueError("broken jinja template")
                return "User: " + str(messages[0]["content"])
        return Tok()
"""
    )

    env = Environment({
        "repo": str(tmp_path),
        "serve_python": sys.executable,
        "serve_env": {"PYTHONPATH": str(fake_pkg)},
    })
    # P2-6: Reranker with working AutoTokenizer but broken AutoProcessor MUST fail preflight.
    rerank_model = {
        "model": "nemotron-rerank-vl-1b-v2",
        "catalog_profile": "nemotron-rerank-vl-1b-v2",
        "family": "rerank",
        "task": "reranking",
        "operation": "rerank",
        "candidate": {"checkpoint": "nvidia/broken-rerank"},
        "reference": {"backend": "reference", "model": "nvidia/broken-rerank"},
    }
    rr = preflight.check_reference_env_compat(env, rerank_model, python=sys.executable)
    assert rr["status"] == "fail"
    assert "processor" in rr["checks"]
    assert "AutoProcessor failed" in rr["checks"]["processor"]

    # P2-7: Gemma-3-1B manifest testcase sets use_chat_template: true; perf suite references catalog_testcase.
    gemma_manifest = tmp_path / "gemma-3-1b.json"
    gemma_manifest.write_text(json.dumps({
        "name": "gemma-3-1b",
        "hf_id": "google/gemma-no-template",
        "testcases": [{"name": "gemma-3-1b", "prompt": "Hi", "use_chat_template": True}],
    }))
    gemma_model = {
        "model": "gemma-3-1b",
        "catalog_profile": "gemma-3-1b",
        "family": "gemma",
        "task": "text_continuation",
        "operation": "generate",
        "candidate": {"checkpoint": "google/gemma-no-template", "manifest": str(gemma_manifest)},
        "reference": {"backend": "reference", "model": "google/gemma-no-template"},
        "performance": {
            "suite": {"suite": "gemma-3-1b-catalog", "source": {"kind": "catalog_testcase", "profile": "gemma-3-1b"}}
        },
    }
    assert preflight._chat_template_requirements(gemma_model) == (True, False)
    gr = preflight.check_reference_env_compat(env, gemma_model, python=sys.executable)
    assert gr["status"] == "fail"
    assert "chat_template" in gr["checks"]

    # Broken Jinja template render MUST also fail even when chat_template attribute is truthy.
    gemma_bad_render = {
        **gemma_model,
        "candidate": {"checkpoint": "google/gemma-bad-render", "manifest": str(gemma_manifest)},
        "reference": {"backend": "reference", "model": "google/gemma-bad-render"},
    }
    gr_bad = preflight.check_reference_env_compat(env, gemma_bad_render, python=sys.executable)
    assert gr_bad["status"] == "fail"
    assert "broken jinja template" in gr_bad["checks"]["chat_template"]


def test_pr_t2_sol_explicit_asset_fetch_and_support_resolution_markers_override_log_heuristics():
    """PR-T2 Sol P2-8: Explicit [asset_fetch] and [support_resolution] markers from builder/model_support win over log noise."""
    noisy_log = "checking libtrtmc_model_demo.so before download\n"
    assert bundles.classify_build_phase(
        "[asset_fetch] cannot download external file tokenizer.json from https://example.com: timed out",
        noisy_log,
    ) == "asset_fetch"
    assert bundles.classify_build_phase(
        "[support_resolution] family 'wrong' does not support this model; omit --family to discover compatible families",
        noisy_log,
    ) == "support_resolution"
    # Even without brackets, both failure patterns map cleanly instead of falling back to engine_build.
    assert bundles.classify_build_phase(
        "cannot download external file tokenizer.json from https://example.com: boom"
    ) == "asset_fetch"
    assert bundles.classify_build_phase(
        "family 'wrong' does not support this model; omit --family to discover compatible families"
    ) == "support_resolution"


def test_pr_t2_sol_r2_p2_directory_in_place_of_required_file_and_vlm_processor_template_and_build_phases(tmp_path, monkeypatch):
    """PR-T2 Sol R2 P2-4, P2-5, P2-6:
    - Nonempty directory named system_prompt.npz is rejected by preflight and cache validation.
    - VLM preflight rejects missing processor.chat_template even when tokenizer.chat_template is set.
    - Truncated HTTP download cleans up .partial and reports [asset_fetch]; AmbiguousFamilyError reports [support_resolution].
    """
    import http.client
    import urllib.request
    from trtmc_aiperf_qual import services
    from trtmc_benchmark import builder
    from trtmc_perf_serving import environments

    # P2-4: Nonempty directory in place of PersonaPlex's system_prompt.npz MUST fail both checks.
    env_dir = tmp_path / "env"
    prep = env_dir / "trtmc-reference" / "personaplex-model"
    prep.mkdir(parents=True)
    (prep / "config.json").write_text("{}\n")
    (prep / "NATM1.pt").write_text("pt\n")
    (prep / "benchmark-capacity.json").write_text("{}\n")
    fake_prompt_dir = prep / "system_prompt.npz"
    fake_prompt_dir.mkdir()
    (fake_prompt_dir / "dummy").write_text("not a file\n")
    model = {
        "model": "personaplex-7b",
        "candidate": {
            "model_directory": "trtmc-reference/personaplex-model",
            "required_files": ["config.json", "system_prompt.npz", "NATM1.pt", "benchmark-capacity.json"],
        },
        "reference": {
            "model_directory": "trtmc-reference/personaplex-model",
            "required_files": ["config.json", "system_prompt.npz", "NATM1.pt", "benchmark-capacity.json"],
        },
    }
    req_paths = services._required_prepared_paths(model)
    assert "trtmc-reference/personaplex-model/system_prompt.npz" in environments._missing_prepared_paths(env_dir, req_paths)
    _, errs = preflight._check_prepared_paths(env_dir, model)
    assert any("system_prompt.npz" in e for e in errs)

    # P2-5: LLaVA-NeXT style VLM with tokenizer.chat_template set but processor.chat_template=None MUST fail vision preflight.
    fake_pkg = tmp_path / "fake_vlm_pkg"
    fake_pkg.mkdir()
    (fake_pkg / "torch.py").write_text("__version__ = '2.0'\n")
    (fake_pkg / "transformers.py").write_text(
        "class _Cfg:\n"
        "    model_type = 'llava_next'\n"
        "    vision_config = {}\n"
        "class _Tok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kwargs):\n"
        "        return 'rendered'\n"
        "class _Proc:\n"
        "    chat_template = None\n"
        "    tokenizer = _Tok()\n"
        "    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):\n"
        "        raise ValueError('processor.chat_template is not set')\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Cfg()\n"
        "class AutoProcessor:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Proc()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Tok()\n"
    )
    vlm_env = Environment({
        "repo": str(tmp_path),
        "serve_python": sys.executable,
        "serve_env": {"PYTHONPATH": str(fake_pkg)},
    })
    llava_model = {
        "model": "llava-next-7b",
        "operation": "generate",
        "candidate": {"checkpoint": "llava-hf/llava-v1.6"},
        "reference": {"backend": "reference", "model": "llava-hf/llava-v1.6"},
        "absolute": [
            {
                "suite": "vision-suite",
                "metric": "exact",
                "suite_definition": {
                    "fields": {"prompt": "prompt", "image": "image_path"},
                    "request": {"use_chat_template": False},
                },
            }
        ],
    }
    assert preflight._chat_template_requirements(llava_model) == (False, True)
    vres = preflight.check_reference_env_compat(vlm_env, llava_model, python=sys.executable)
    assert vres["status"] == "fail"
    assert "chat_template" in vres["checks"]

    # P2-6a: Truncated HTTP download must raise BenchmarkError([asset_fetch]) and delete .partial.
    class _BrokenResp:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def read(self, n=-1):
            raise http.client.IncompleteRead(b"part", expected=100)

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=600: _BrokenResp())
    model_dir = tmp_path / "ckpt"
    model_dir.mkdir()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"external_files": [{"path": "tok.json", "url": "https://example.com/tok.json"}]}))
    dest = tmp_path / "dl"
    with pytest.raises(builder.BenchmarkError) as dl_exc:
        builder._with_external_files(manifest_path, model_dir, dest)
    assert "[asset_fetch]" in str(dl_exc.value)
    assert bundles.classify_build_phase(str(dl_exc.value)) == "asset_fetch"
    assert not (dest / "tok.json.partial").exists()

    # P2-6b: [support_resolution] prefix from ambiguous family errors classifies cleanly.
    assert (
        bundles.classify_build_phase(
            "[support_resolution] Multiple families match this model: fam_a, fam_b."
        )
        == "support_resolution"
    )


def test_pr_t2_sol_r3_p2_short_http_response_vlm_tokenized_probe_and_prepared_dir_symlink(tmp_path, monkeypatch):
    """PR-T2 Sol R3 P2-6, P2-7, P2-8: Short Content-Length HTTP body fails asset_fetch without publishing;
    VLM preflight validates tokenized image chat template; prepared directory symlinks validate cleanly."""
    import http.client
    import io
    import urllib.request
    from trtmc_benchmark import builder
    from trtmc_perf_serving import environments

    # P2-6: Real HTTPResponse advertising 100 bytes but delivering only 5 bytes.
    class _FakeSock:
        def makefile(self, mode):
            return io.BytesIO(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nshort")

    def fake_urlopen(url, timeout=600):
        resp = http.client.HTTPResponse(_FakeSock())
        resp.begin()
        return resp

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    model_dir = tmp_path / "ckpt_short"
    model_dir.mkdir()
    manifest_path = tmp_path / "manifest_short.json"
    manifest_path.write_text(json.dumps({"external_files": [{"path": "tokenizer.json", "url": "https://example.invalid/tok"}]}))
    dest = tmp_path / "stage_short"
    with pytest.raises(builder.BenchmarkError) as exc_info:
        builder._with_external_files(manifest_path, model_dir, dest)
    assert "[asset_fetch]" in str(exc_info.value)
    assert not (dest / "tokenizer.json").exists()
    assert not (dest / "tokenizer.json.partial").exists()

    # P2-7: VLM processor passes tokenize=False but fails tokenize=True image request -> preflight must fail.
    fake_pkg = tmp_path / "fake_vlm_tok"
    (fake_pkg / "transformers").mkdir(parents=True)
    (fake_pkg / "torch.py").write_text("__version__ = '2.0'\n")
    (fake_pkg / "transformers" / "__init__.py").write_text(
        "class AutoConfig:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, *a, **kw):\n"
        "        return type('Cfg', (), {'model_type': 'vlm', 'vision_config': object()})()\n"
        "class AutoProcessor:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, *a, **kw):\n"
        "        class _Proc:\n"
        "            chat_template = 'ok'\n"
        "            tokenizer = object()\n"
        "            def apply_chat_template(self, messages, *, tokenize=False, **kwargs):\n"
        "                if not tokenize:\n"
        "                    return '<image>Describe.'\n"
        "                raise ValueError('image processor initialization failed')\n"
        "        return _Proc()\n"
    )
    vlm_env = Environment({
        "repo": str(tmp_path), "serve_python": sys.executable, "serve_env": {"PYTHONPATH": str(fake_pkg)},
    })
    vlm_model = {
        "model": "vlm-tok-fail", "operation": "generate",
        "candidate": {"checkpoint": "org/vlm"}, "reference": {"backend": "reference", "model": "org/vlm"},
        "absolute": [{"suite": "vision", "metric": "exact", "suite_definition": {"fields": {"prompt": "prompt", "image": "image_path"}}}],
    }
    vres = preflight.check_reference_env_compat(vlm_env, vlm_model, python=sys.executable)
    assert vres["status"] == "fail"
    assert "image processor initialization failed" in str(vres["checks"].get("chat_template", ""))

    # P2-8: Valid prepared directory symlink must not be rejected as missing regular file.
    env_dir = tmp_path / "ref_env_dir_link"
    shared = tmp_path / "shared_weights"
    shared.mkdir()
    (shared / "config.json").write_text("{}\n")
    (env_dir / "trtmc-reference").mkdir(parents=True)
    (env_dir / "trtmc-reference" / "prepared-model").symlink_to(shared)
    recorded = environments._snapshot_prepared_files(env_dir)
    (env_dir / environments.PREPARED_FILES_MANIFEST).write_text(json.dumps(recorded))
    assert "trtmc-reference/prepared-model/" in recorded
    assert environments._missing_prepared_paths(env_dir) == []


def test_pr_t2_sol_r4_p2_vision_preflight_output_and_text_only_and_symlink_required_files(tmp_path):
    """PR-T2 Sol R4 P2-3 & P2-4:
    - P2-3a: Vision preflight rejects empty dict / missing .to() / missing input_ids from apply_chat_template(tokenize=True).
    - P2-3b: Vision request against text-only reference (no vision_config) fails preflight instead of falling back to text template.
    - P2-4: Regular required file inside a valid prepared-directory symlink passes _missing_prepared_paths."""
    # P2-3a: VLM processor returning empty {} on tokenize=True must fail.
    fake_empty = tmp_path / "fake_vlm_empty"
    fake_empty.mkdir()
    (fake_empty / "torch.py").write_text("__version__ = '2.0'\n")
    (fake_empty / "transformers.py").write_text(
        "class _Cfg:\n"
        "    model_type = 'llava'\n"
        "    vision_config = {}\n"
        "class _Tok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    def apply_chat_template(self, msgs, **kw): return 'ok'\n"
        "class _Proc:\n"
        "    chat_template = '{{ messages }}'\n"
        "    tokenizer = _Tok()\n"
        "    def apply_chat_template(self, msgs, tokenize=False, **kw):\n"
        "        return 'rendered' if not tokenize else {}\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Cfg()\n"
        "class AutoProcessor:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Proc()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Tok()\n"
    )
    vlm_model = {
        "model": "vlm-empty-tok",
        "operation": "generate",
        "candidate": {"checkpoint": "org/vlm"},
        "reference": {"backend": "reference", "model": "org/vlm"},
        "absolute": [{"suite": "vision", "metric": "exact", "suite_definition": {"fields": {"prompt": "prompt", "image": "image_path"}}}],
    }
    res_empty = preflight.check_reference_env_compat(
        Environment({"repo": str(tmp_path), "serve_python": sys.executable, "serve_env": {"PYTHONPATH": str(fake_empty)}}),
        vlm_model,
        python=sys.executable,
    )
    assert res_empty["status"] == "fail"
    assert ".to()" in str(res_empty["checks"].get("chat_template", "")) or "input_ids" in str(res_empty["checks"].get("chat_template", ""))

    # P2-3b: Text-only reference (no vision_config) receiving vision request must fail preflight.
    fake_text = tmp_path / "fake_text_only"
    fake_text.mkdir()
    (fake_text / "torch.py").write_text("__version__ = '2.0'\n")
    (fake_text / "transformers.py").write_text(
        "class _Cfg:\n"
        "    model_type = 'llama'\n"
        "class _Tok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    def apply_chat_template(self, msgs, **kw): return 'rendered'\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Cfg()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Tok()\n"
    )
    res_text = preflight.check_reference_env_compat(
        Environment({"repo": str(tmp_path), "serve_python": sys.executable, "serve_env": {"PYTHONPATH": str(fake_text)}}),
        vlm_model,
        python=sys.executable,
    )
    assert res_text["status"] == "fail"
    assert "vision_config" in str(res_text["checks"].get("chat_template", ""))

    # P2-4: Explicit required regular file inside a symlinked prepared directory must pass.
    from trtmc_perf_serving import environments
    env_dir = tmp_path / "ref_env_req_link"
    shared = tmp_path / "shared_prepared"
    shared.mkdir()
    (shared / "weights.safetensors").write_bytes(b"W" * 32)
    (env_dir / "trtmc-reference").mkdir(parents=True)
    (env_dir / "trtmc-reference" / "prepared").symlink_to(shared)
    assert environments._missing_prepared_paths(
        env_dir, required_paths=("trtmc-reference/prepared/weights.safetensors",)
    ) == []
    assert environments._missing_prepared_paths(
        env_dir, required_paths=("trtmc-reference/prepared/missing.safetensors",)
    ) == ["trtmc-reference/prepared/missing.safetensors"]


def test_pr_t2_sol_r5_p2_mapped_vision_fields_and_unusable_chat_template_outputs(tmp_path):
    """PR-T2 Sol R5 P2-3 & P2-4:
    - P2-3: Mapped fields like {photo: image_path} must trigger vision chat-template requirements.
    - P2-4: Non-callable apply_chat_template and 1D vision input_ids must both fail chat_template preflight.
    """
    # P2-3: Source field renamed to request field image_path.
    mapped_model = {
        "model": "vlm-mapped-field",
        "operation": "generate",
        "candidate": {"checkpoint": "org/vlm"},
        "reference": {"backend": "reference", "model": "org/vlm"},
        "absolute": [
            {
                "suite": "vision-mapped",
                "metric": "exact",
                "endpoint": "chat",
                "suite_definition": {
                    "fields": {"question": "prompt", "photo": "image_path"},
                    "request": {"use_chat_template": True},
                },
            }
        ],
    }
    assert preflight._chat_template_requirements(mapped_model) == (False, True)

    # P2-4a: Renderer with apply_chat_template = None must fail preflight.
    fake_noncallable = tmp_path / "fake_noncallable"
    fake_noncallable.mkdir()
    (fake_noncallable / "torch.py").write_text("__version__ = '2.0'\n")
    (fake_noncallable / "transformers.py").write_text(
        "class _Cfg:\n"
        "    model_type = 'llama'\n"
        "class _Tok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    apply_chat_template = None\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Cfg()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Tok()\n"
    )
    text_model = {
        "model": "text-noncallable",
        "operation": "generate",
        "candidate": {"checkpoint": "org/text"},
        "reference": {"backend": "reference", "model": "org/text"},
        "catalog_request": {"use_chat_template": True},
    }
    res_nc = preflight.check_reference_env_compat(
        Environment({"repo": str(tmp_path), "serve_python": sys.executable, "serve_env": {"PYTHONPATH": str(fake_noncallable)}}),
        text_model,
        python=sys.executable,
    )
    assert res_nc["status"] == "fail"
    assert "apply_chat_template" in str(res_nc["checks"].get("chat_template", ""))

    # P2-4b: Vision processor returning 1D input_ids must fail preflight (serving indexes input_ids.shape[1]).
    fake_1d = tmp_path / "fake_1d_vision"
    fake_1d.mkdir()
    (fake_1d / "torch.py").write_text("__version__ = '2.0'\n")
    (fake_1d / "transformers.py").write_text(
        "class _Arr:\n"
        "    shape = (8,)\n"
        "    def __len__(self): return 8\n"
        "class _Batch(dict):\n"
        "    def to(self, *a, **k): return self\n"
        "class _Cfg:\n"
        "    model_type = 'llava_next'\n"
        "    vision_config = {}\n"
        "class _Tok:\n"
        "    chat_template = '{{ messages }}'\n"
        "class _Proc:\n"
        "    chat_template = '{{ messages }}'\n"
        "    tokenizer = _Tok()\n"
        "    def apply_chat_template(self, msgs, tokenize=False, **kw):\n"
        "        if not tokenize: return 'rendered'\n"
        "        return _Batch({'input_ids': _Arr()})\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Cfg()\n"
        "class AutoProcessor:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Proc()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Proc()\n"
    )
    res_1d = preflight.check_reference_env_compat(
        Environment({"repo": str(tmp_path), "serve_python": sys.executable, "serve_env": {"PYTHONPATH": str(fake_1d)}}),
        mapped_model,
        python=sys.executable,
    )
    assert res_1d["status"] == "fail"
    assert "2D" in str(res_1d["checks"].get("chat_template", "")) or "input_ids" in str(res_1d["checks"].get("chat_template", ""))


def test_pr_t2_sol_r6_p2_1_and_p2_2_inline_chat_template_and_candidate_noncallable(tmp_path):
    """PR-T2 Sol R6 P2-1 & P2-2:
    - P2-1: Inline suite records carrying use_chat_template: true or messages must trigger text chat preflight.
    - P2-2: Distinct candidate tokenizer with apply_chat_template = None must fail candidate_chat_template."""
    inline_model = {
        "model": "inline-chat",
        "operation": "generate",
        "candidate": {"checkpoint": "org/cand"},
        "reference": {"backend": "reference", "model": "org/ref"},
        "absolute": [{
            "suite": "inline-s",
            "metric": "exact",
            "suite_definition": {
                "suite": "inline-s",
                "version": "1",
                "selection": {"count": 1},
                "source": {
                    "kind": "inline",
                    "records": [{"id": "r1", "request": {"prompt": "hi", "use_chat_template": True}}],
                },
            },
        }],
    }
    assert preflight._chat_template_requirements(inline_model) == (True, False)

    fake_pkg = tmp_path / "fake_cand_noncallable"
    fake_pkg.mkdir()
    (fake_pkg / "torch.py").write_text("__version__ = '2.0'\n")
    (fake_pkg / "transformers.py").write_text(
        "class _Cfg:\n"
        "    model_type = 'llama'\n"
        "class _Tensor:\n"
        "    shape = (1, 3)\n"
        "class _Batch(dict):\n"
        "    def to(self, *a, **k): return self\n"
        "class _RefTok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    def apply_chat_template(self, msgs, tokenize=True, **kw):\n"
        "        return _Batch(input_ids=_Tensor()) if tokenize else 'rendered'\n"
        "class _CandTok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    apply_chat_template = None\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Cfg()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(name, *a, **k):\n"
        "        return _CandTok() if 'cand' in str(name) else _RefTok()\n"
    )
    res = preflight.check_reference_env_compat(
        Environment({"repo": str(tmp_path), "serve_python": sys.executable, "serve_env": {"PYTHONPATH": str(fake_pkg)}}),
        inline_model,
        python=sys.executable,
    )
    assert res["status"] == "fail"
    assert res["checks"].get("chat_template") == "ok"
    assert "apply_chat_template" in str(res["checks"].get("candidate_chat_template", ""))


def test_pr_t2_sol_r7_p2_2_dotted_inline_fields_and_p2_3_candidate_serve_python_and_enable_thinking(tmp_path):
    """PR-T2 Sol R7 P2-2 & P2-3:
    - P2-2: Dotted inline fields like options.chat -> use_chat_template trigger chat-template preflight.
    - P2-3a: Candidate chat tokenizer missing enable_thinking support fails preflight.
    - P2-3b: Candidate chat tokenizer broken in serve_python (even when OK in ref_python) fails preflight."""
    dotted_model = {
        "model": "dotted-chat",
        "operation": "generate",
        "candidate": {"checkpoint": "org/dotted-cand"},
        "reference": {"backend": "reference", "model": "org/dotted-ref"},
        "absolute": [{
            "suite": "dotted-inline",
            "metric": "exact",
            "suite_definition": {
                "name": "dotted-inline",
                "fields": {"options.chat": "use_chat_template", "prompt": "prompt"},
                "selection": {"count": 1},
                "source": {
                    "kind": "inline",
                    "records": [{"id": "r1", "prompt": "hi", "options": {"chat": True}}],
                },
            },
        }],
    }
    assert preflight._chat_template_requirements(dotted_model) == (True, False)

    # P2-3a: apply_chat_template rejecting enable_thinking kwarg must fail preflight.
    fake_no_think = tmp_path / "fake_no_think"
    fake_no_think.mkdir()
    (fake_no_think / "torch.py").write_text("__version__ = '2.0'\n")
    (fake_no_think / "transformers.py").write_text(
        "class _Cfg:\n"
        "    model_type = 'llama'\n"
        "class _Tensor:\n"
        "    shape = (1, 3)\n"
        "class _Batch(dict):\n"
        "    def to(self, *a, **k): return self\n"
        "class _RefTok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    def apply_chat_template(self, msgs, tokenize=True, **kw):\n"
        "        return _Batch(input_ids=_Tensor()) if tokenize else 'rendered'\n"
        "class _NoThinkCandTok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):\n"
        "        return 'rendered'\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Cfg()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(name, *a, **k):\n"
        "        return _NoThinkCandTok() if 'cand' in str(name) else _RefTok()\n"
    )
    res_nt = preflight.check_reference_env_compat(
        Environment({"repo": str(tmp_path), "serve_python": sys.executable, "serve_env": {"PYTHONPATH": str(fake_no_think)}}),
        dotted_model,
        python=sys.executable,
    )
    assert res_nt["status"] == "fail"
    assert res_nt["checks"].get("chat_template") == "ok"
    assert "enable_thinking" in str(res_nt["checks"].get("candidate_chat_template", ""))

    # P2-3b: Working in ref_python but broken (apply_chat_template=None) in serve_python fails preflight.
    ref_pkg = tmp_path / "ref_pkg"
    serve_pkg = tmp_path / "serve_pkg"
    ref_pkg.mkdir()
    serve_pkg.mkdir()
    (ref_pkg / "torch.py").write_text("__version__ = '2.0'\n")
    (serve_pkg / "torch.py").write_text("__version__ = '2.0'\n")
    (ref_pkg / "transformers.py").write_text(
        "class _Cfg:\n"
        "    model_type = 'llama'\n"
        "class _Tensor:\n"
        "    shape = (1, 3)\n"
        "class _Batch(dict):\n"
        "    def to(self, *a, **k): return self\n"
        "class _Tok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    def apply_chat_template(self, msgs, tokenize=True, **kw):\n"
        "        return _Batch(input_ids=_Tensor()) if tokenize else 'rendered'\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Cfg()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Tok()\n"
    )
    (serve_pkg / "transformers.py").write_text(
        "class _BadTok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    apply_chat_template = None\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _BadTok()\n"
    )
    ref_wrap = tmp_path / "ref_python.sh"
    serve_wrap = tmp_path / "serve_python.sh"
    ref_wrap.write_text(f"#!/bin/sh\nPYTHONPATH={ref_pkg} exec {sys.executable} \"$@\"\n")
    serve_wrap.write_text(f"#!/bin/sh\nPYTHONPATH={serve_pkg} exec {sys.executable} \"$@\"\n")
    ref_wrap.chmod(0o755)
    serve_wrap.chmod(0o755)
    res_split = preflight.check_reference_env_compat(
        Environment({"repo": str(tmp_path), "serve_python": str(serve_wrap)}),
        dotted_model,
        python=str(ref_wrap),
    )
    assert res_split["status"] == "fail"
    assert "apply_chat_template" in str(res_split["checks"].get("candidate_chat_template", ""))


def test_pr_t2_sol_r8_p2_4_5_6_manifest_chat_and_serving_parity(tmp_path):
    """PR-T2 Sol R8 P2-4, P2-5, P2-6:
    - P2-4: Local json_manifest mapping options.chat -> use_chat_template must trigger chat preflight.
    - P2-5a: Candidate tokenizer requiring trust_remote_code must FAIL preflight (matching serving CLI).
    - P2-5b: When serve_python != ref_python, candidate import failure in ref_python must NOT fail preflight
             when serve_python renders candidate chat cleanly.
    - P2-6: Reference text preflight must reject a string-only tokenizer that rejects return_tensors or does
            not return a .to()-capable mapping with 2D input_ids."""
    # P2-4: json_manifest with mapped chat field
    data_root = tmp_path / "data_r8"
    data_root.mkdir()
    manifest_file = data_root / "chat.jsonl"
    manifest_file.write_text(json.dumps({"id": "1", "prompt": "hi", "options": {"chat": True}}) + "\n")
    manifest_model = {
        "model": "manifest-chat",
        "operation": "generate",
        "candidate": {"checkpoint": "org/m-cand"},
        "reference": {"backend": "reference", "model": "org/m-ref"},
        "absolute": [{
            "suite": "manifest-s",
            "metric": "exact",
            "suite_definition": {
                "name": "manifest-s",
                "fields": {"options.chat": "use_chat_template", "prompt": "prompt"},
                "selection": {"count": 1},
                "source": {"kind": "json_manifest", "path": "chat.jsonl"},
            },
        }],
    }
    env_p2_4 = Environment({"repo": str(tmp_path), "data_root": str(data_root), "serve_python": sys.executable})
    assert preflight._chat_template_requirements(manifest_model, environment=env_p2_4) == (True, False)
    # Also verify non-inline fallback when manifest is not present locally.
    assert preflight._chat_template_requirements(manifest_model, environment=None) == (True, False)

    # P2-5a: Candidate tokenizer requiring trust_remote_code fails preflight even with reference.trust_remote_code=True.
    pkg_trc = tmp_path / "pkg_trc"
    pkg_trc.mkdir()
    (pkg_trc / "torch.py").write_text("__version__ = '2.0'\n")
    (pkg_trc / "transformers.py").write_text(
        "class _Cfg:\n"
        "    model_type = 'llama'\n"
        "class _Tensor:\n"
        "    shape = (1, 3)\n"
        "class _Batch(dict):\n"
        "    def to(self, *a, **k): return self\n"
        "class _Tok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    def apply_chat_template(self, msgs, tokenize=True, **kw):\n"
        "        return _Batch(input_ids=_Tensor()) if tokenize else 'rendered'\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Cfg()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(name, *a, **k):\n"
        "        if not k.get('trust_remote_code'):\n"
        "            raise ValueError('requires trust_remote_code=True')\n"
        "        return _Tok()\n"
    )
    trc_model = {
        "model": "trc-chat",
        "operation": "generate",
        "candidate": {"checkpoint": "org/trc-model"},
        "reference": {"backend": "reference", "model": "org/trc-model", "trust_remote_code": True},
        "catalog_request": {"prompt": "hi", "use_chat_template": True},
    }
    res_trc = preflight.check_reference_env_compat(
        Environment({"repo": str(tmp_path), "serve_python": sys.executable, "serve_env": {"PYTHONPATH": str(pkg_trc)}}),
        trc_model,
        python=sys.executable,
    )
    assert res_trc["status"] == "fail"
    assert res_trc["checks"].get("chat_template") == "ok"
    assert "trust_remote_code" in str(res_trc["checks"].get("candidate_chat_template", ""))

    # P2-5b: When serve_python != ref_python, candidate load failure in ref_python must NOT fail preflight
    # when serve_python loads and renders candidate chat cleanly.
    ref_pkg_5b = tmp_path / "ref_pkg_5b"
    serve_pkg_5b = tmp_path / "serve_pkg_5b"
    ref_pkg_5b.mkdir()
    serve_pkg_5b.mkdir()
    (ref_pkg_5b / "torch.py").write_text("__version__ = '2.0'\n")
    (serve_pkg_5b / "torch.py").write_text("__version__ = '2.0'\n")
    (ref_pkg_5b / "transformers.py").write_text(
        "class _Cfg:\n"
        "    model_type = 'llama'\n"
        "class _Tensor:\n"
        "    shape = (1, 3)\n"
        "class _Batch(dict):\n"
        "    def to(self, *a, **k): return self\n"
        "class _RefTok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    def apply_chat_template(self, msgs, tokenize=True, **kw):\n"
        "        return _Batch(input_ids=_Tensor()) if tokenize else 'rendered'\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Cfg()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(name, *a, **k):\n"
        "        if 'cand' in str(name):\n"
        "            raise ImportError('cand tokenizer missing in ref env')\n"
        "        return _RefTok()\n"
    )
    (serve_pkg_5b / "transformers.py").write_text(
        "class _CandTok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):\n"
        "        return 'rendered'\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(name, *a, **k): return _CandTok()\n"
    )
    ref_wrap_5b = tmp_path / "ref_5b.sh"
    serve_wrap_5b = tmp_path / "serve_5b.sh"
    ref_wrap_5b.write_text(f"#!/bin/sh\nPYTHONPATH={ref_pkg_5b} exec {sys.executable} \"$@\"\n")
    serve_wrap_5b.write_text(f"#!/bin/sh\nPYTHONPATH={serve_pkg_5b} exec {sys.executable} \"$@\"\n")
    ref_wrap_5b.chmod(0o755)
    serve_wrap_5b.chmod(0o755)
    split_model_5b = {
        "model": "split-5b",
        "operation": "generate",
        "candidate": {"checkpoint": "org/only-in-serve-cand"},
        "reference": {"backend": "reference", "model": "org/only-in-ref"},
        "catalog_request": {"prompt": "hi", "use_chat_template": True},
    }
    res_5b = preflight.check_reference_env_compat(
        Environment({"repo": str(tmp_path), "serve_python": str(serve_wrap_5b)}),
        split_model_5b,
        python=str(ref_wrap_5b),
    )
    assert res_5b["status"] == "pass", f"unexpected failure: {res_5b}"
    assert res_5b["checks"].get("chat_template") == "ok"
    assert res_5b["checks"].get("candidate_chat_template") == "ok"

    # P2-6: String-only reference tokenizer rejecting return_tensors must FAIL preflight.
    pkg_str_only = tmp_path / "pkg_str_only"
    pkg_str_only.mkdir()
    (pkg_str_only / "torch.py").write_text("__version__ = '2.0'\n")
    (pkg_str_only / "transformers.py").write_text(
        "class _Cfg:\n"
        "    model_type = 'llama'\n"
        "class _StrOnlyTok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):\n"
        "        return 'rendered'\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Cfg()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _StrOnlyTok()\n"
    )
    res_p2_6 = preflight.check_reference_env_compat(
        Environment({"repo": str(tmp_path), "serve_python": sys.executable, "serve_env": {"PYTHONPATH": str(pkg_str_only)}}),
        {
            "model": "str-only",
            "operation": "generate",
            "candidate": {"checkpoint": "org/str-only"},
            "reference": {"backend": "reference", "model": "org/str-only"},
            "catalog_request": {"prompt": "hi", "use_chat_template": True},
        },
        python=sys.executable,
    )
    assert res_p2_6["status"] == "fail"
    assert "return_tensors" in str(res_p2_6["checks"].get("chat_template", "")) or "return_dict" in str(
        res_p2_6["checks"].get("chat_template", "")
    )


def test_pr_t2_sol_r9_p1_4_and_p2_6_7_8_ref_rev_manifest_sha_vlm_cand_and_broken_torch(tmp_path):
    """PR-T2 Sol R9 P1-4, P2-6, P2-7, and P2-8 preflight regression tests."""
    import hashlib

    # P1-4: With explicit reference.model == candidate.checkpoint and unset reference.revision,
    # preflight must probe reference with revision=None (matching perf_serving CLI), not candidate.revision.
    pkg_rev = tmp_path / "pkg_ref_rev"
    pkg_rev.mkdir()
    (pkg_rev / "torch.py").write_text("__version__ = '2.0'\n")
    (pkg_rev / "transformers.py").write_text(
        "class _Cfg:\n"
        "    model_type = 'llama'\n"
        "class _Tok:\n"
        "    pass\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(model_id, **kw):\n"
        "        if kw.get('revision') is not None:\n"
        "            raise RuntimeError(f'unexpected revision={kw.get(\"revision\")!r}')\n"
        "        return _Cfg()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(model_id, **kw):\n"
        "        if kw.get('revision') is not None:\n"
        "            raise RuntimeError(f'unexpected tok revision={kw.get(\"revision\")!r}')\n"
        "        return _Tok()\n"
    )
    res_p1_4 = preflight.check_reference_env_compat(
        Environment({"repo": str(tmp_path), "serve_python": sys.executable, "serve_env": {"PYTHONPATH": str(pkg_rev)}}),
        {
            "model": "same-repo-ref-rev",
            "operation": "generate",
            "candidate": {"checkpoint": "org/same", "revision": "cand-pin"},
            "reference": {"backend": "reference", "model": "org/same"},
        },
        python=sys.executable,
    )
    assert res_p1_4["status"] == "pass", f"reference preflight wrongly passed candidate revision: {res_p1_4}"

    # P2-6a: SHA-256 verified manifest with embedded request.use_chat_template=true triggers chat preflight.
    # P2-6b: Mapped false flag in a SHA-256 verified manifest must NOT cause a false chat preflight failure.
    data_root = tmp_path / "data_p2_6"
    data_root.mkdir()
    m_true = data_root / "chat_true.json"
    m_true.write_text(json.dumps([{"id": "1", "request": {"prompt": "hi", "use_chat_template": True}}]))
    sha_true = hashlib.sha256(m_true.read_bytes()).hexdigest()
    m_false = data_root / "chat_false.json"
    m_false.write_text(json.dumps([{"id": "1", "prompt": "hi", "options": {"chat": False}}]))
    sha_false = hashlib.sha256(m_false.read_bytes()).hexdigest()
    env_p2_6 = Environment({"repo": str(tmp_path), "data_root": str(data_root), "serve_python": sys.executable})
    model_true = {
        "model": "m-sha-true",
        "operation": "generate",
        "candidate": {"checkpoint": "org/m"},
        "reference": {"backend": "reference", "model": "org/m"},
        "absolute": [{
            "suite": "s-true",
            "metric": "exact",
            "suite_definition": {
                "suite": "s-true",
                "version": "1",
                "selection": {"method": "first", "count": 1},
                "source": {"kind": "json_manifest", "path": "chat_true.json", "sha256": sha_true},
            },
        }],
    }
    model_false = {
        "model": "m-sha-false",
        "operation": "generate",
        "candidate": {"checkpoint": "org/m"},
        "reference": {"backend": "reference", "model": "org/m"},
        "absolute": [{
            "suite": "s-false",
            "metric": "exact",
            "suite_definition": {
                "suite": "s-false",
                "version": "1",
                "selection": {"method": "first", "count": 1},
                "fields": {"options.chat": "use_chat_template"},
                "source": {"kind": "json_manifest", "path": "chat_false.json", "sha256": sha_false},
            },
        }],
    }
    assert preflight._chat_template_requirements(model_true, env_p2_6) == (True, False)
    assert preflight._chat_template_requirements(model_false, env_p2_6) == (False, False)

    # P2-7: Same-interpreter VLM whose AutoProcessor.tokenizer works but AutoTokenizer fails must FAIL preflight.
    pkg_vlm = tmp_path / "pkg_vlm_p2_7"
    pkg_vlm.mkdir()
    (pkg_vlm / "torch.py").write_text("__version__ = '2.0'\n")
    (pkg_vlm / "transformers.py").write_text(
        "class _Arr:\n"
        "    shape = (1, 4)\n"
        "class _Batch(dict):\n"
        "    def to(self, *a, **k): return self\n"
        "class _Cfg:\n"
        "    model_type = 'llava_next'\n"
        "    vision_config = {}\n"
        "class _Tok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    def apply_chat_template(self, msgs, tokenize=False, **kw):\n"
        "        if not tokenize: return 'rendered'\n"
        "        return _Batch({'input_ids': _Arr()})\n"
        "class _Proc:\n"
        "    chat_template = '{{ messages }}'\n"
        "    tokenizer = _Tok()\n"
        "    def apply_chat_template(self, msgs, tokenize=False, **kw):\n"
        "        if not tokenize: return 'rendered'\n"
        "        return _Batch({'input_ids': _Arr()})\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Cfg()\n"
        "class AutoProcessor:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Proc()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): raise RuntimeError('AutoTokenizer broken for candidate')\n"
    )
    res_p2_7 = preflight.check_reference_env_compat(
        Environment({"repo": str(tmp_path), "serve_python": sys.executable, "serve_env": {"PYTHONPATH": str(pkg_vlm)}}),
        {
            "model": "vlm-same-interp",
            "operation": "generate",
            "candidate": {"checkpoint": "org/vlm"},
            "reference": {"backend": "reference", "model": "org/vlm"},
            "catalog_request": {"prompt": "hi", "use_chat_template": True},
        },
        python=sys.executable,
    )
    assert res_p2_7["status"] == "fail"
    assert "AutoTokenizer broken for candidate" in str(res_p2_7["checks"].get("candidate_chat_template", ""))

    # P2-8: Broken torch import in reference interpreter must FAIL chat preflight instead of falling back to lists.
    pkg_notorch = tmp_path / "pkg_notorch_p2_8"
    pkg_notorch.mkdir()
    (pkg_notorch / "torch.py").write_text("raise ImportError('broken torch')\n")
    (pkg_notorch / "transformers.py").write_text(
        "class _Cfg:\n"
        "    model_type = 'llama'\n"
        "class _ListTok:\n"
        "    chat_template = '{{ messages }}'\n"
        "    def apply_chat_template(self, msgs, tokenize=False, **kw):\n"
        "        if not tokenize: return 'rendered'\n"
        "        return {'input_ids': [[1, 2, 3]]}\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Cfg()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _ListTok()\n"
    )
    res_p2_8 = preflight.check_reference_env_compat(
        Environment({"repo": str(tmp_path), "serve_python": sys.executable, "serve_env": {"PYTHONPATH": str(pkg_notorch)}}),
        {
            "model": "broken-torch-chat",
            "operation": "generate",
            "candidate": {"checkpoint": "org/bt"},
            "reference": {"backend": "reference", "model": "org/bt"},
            "catalog_request": {"prompt": "hi", "use_chat_template": True},
        },
        python=sys.executable,
    )
    assert res_p2_8["status"] == "fail"
    assert "broken torch" in str(res_p2_8["checks"].get("chat_template", ""))


def test_pr_t2_sol_r10_p2_e_f_g_h(tmp_path, monkeypatch):
    """PR-T2 Sol R10 P2-E, P2-F, P2-G, and P2-H regression tests."""
    import json
    from trtmc_perf_serving import environments

    # P2-E: environments.reference_python must validate _missing_prepared_paths while STILL holding
    # the shared coordination lock so a concurrent evictor cannot quarantine the repo mid-validation.
    ref_root_e = tmp_path / "ref_envs_e"
    ref_root_e.mkdir()
    prep_e = tmp_path / "prep_e.py"
    prep_e.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "env_dir = Path(sys.argv[1])\n"
        "f = env_dir / 'trtmc-reference' / 'asset.bin'\n"
        "f.parent.mkdir(parents=True, exist_ok=True)\n"
        "f.write_bytes(b'ok')\n"
    )
    lock_held_at_validate = {"held": False}
    real_missing = environments._missing_prepared_paths

    def _spy_missing(environment, required_paths=()):
        import threading
        held = getattr(threading.current_thread(), "_trtmc_coord_locks", set())
        lock_held_at_validate["held"] = "__trtmc_coord__" in held
        return real_missing(environment, required_paths)

    monkeypatch.setattr(environments, "_missing_prepared_paths", _spy_missing)
    py_e = environments.reference_python(
        None,
        ref_root_e,
        prepare=prep_e,
        required_paths=("trtmc-reference/asset.bin",),
    )
    assert py_e.is_file()
    assert lock_held_at_validate["held"] is True, "_missing_prepared_paths ran outside shared coord lock"

    # P2-F: Pinned hf_file suite cached in hf_hub_cache containing request.use_chat_template: true
    # must trigger text chat-template detection in preflight.
    hub_f = tmp_path / "hub_p2_f"
    ds_rev = "1" * 40
    ds_file = hub_f / "datasets--org--chatds" / "snapshots" / ds_rev / "samples.jsonl"
    ds_file.parent.mkdir(parents=True)
    ds_file.write_text(
        json.dumps({"id": "s1", "request": {"prompt": "hi", "use_chat_template": True}}) + "\n",
        encoding="utf-8",
    )
    env_f = Environment({"repo": str(tmp_path), "hf_hub_cache": str(hub_f)})
    model_f = {
        "model": "m-hf-file-chat",
        "operation": "generate",
        "candidate": {"checkpoint": "org/m"},
        "reference": {"backend": "reference", "model": "org/m"},
        "absolute": [{
            "suite": "hf-chat",
            "metric": "exact",
            "suite_definition": {
                "suite": "hf-chat",
                "version": "1",
                "selection": {"method": "first", "count": 1},
                "source": {"kind": "hf_file", "repo": "org/chatds", "filename": "samples.jsonl", "revision": ds_rev},
            },
        }],
    }
    assert preflight._chat_template_requirements(model_f, env_f) == (True, False)

    # P2-G: Ordinary completions (no chat template) MUST fail preflight when torch import is broken.
    pkg_g = tmp_path / "pkg_notorch_completions"
    pkg_g.mkdir()
    (pkg_g / "torch.py").write_text("raise ImportError('broken torch for completions')\n")
    (pkg_g / "transformers.py").write_text(
        "class _Cfg:\n"
        "    model_type = 'llama'\n"
        "class _Tok:\n"
        "    pass\n"
        "class AutoConfig:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Cfg()\n"
        "class AutoTokenizer:\n"
        "    @staticmethod\n"
        "    def from_pretrained(*a, **k): return _Tok()\n"
    )
    res_g = preflight.check_reference_env_compat(
        Environment({"repo": str(tmp_path), "serve_python": sys.executable, "serve_env": {"PYTHONPATH": str(pkg_g)}}),
        {
            "model": "broken-torch-completions",
            "operation": "generate",
            "endpoint": "completions",
            "candidate": {"checkpoint": "org/bt-comp"},
            "reference": {"backend": "reference", "model": "org/bt-comp"},
            "catalog_request": {"prompt": "hi"},
        },
        python=sys.executable,
    )
    assert res_g["status"] == "fail"
    assert "broken torch for completions" in str(res_g["checks"].get("torch", ""))

    # P2-H: Empty .prepared-files.json ([]) must reject cached env reuse in both lookup and reference_python.
    monkeypatch.setattr(environments, "_missing_prepared_paths", real_missing)
    env_dir_h = py_e.parent.parent
    (env_dir_h / "trtmc-reference" / "asset.bin").unlink()
    (env_dir_h / environments.PREPARED_FILES_MANIFEST).write_text("[]\n", encoding="utf-8")
    assert environments.find_cached_reference_python(None, ref_root_e, prepare=prep_e) is None
    py_h = environments.reference_python(None, ref_root_e, prepare=prep_e)
    assert py_h.parent.parent != env_dir_h
    assert (py_h.parent.parent / "trtmc-reference" / "asset.bin").is_file()


def test_preflight_resolves_named_and_all_catalog_testcases(tmp_path):
    """Named catalog_testcase and all_testcases must inspect the selected testcase(s), not just testcases[0]."""
    manifest = tmp_path / "multi-tc.json"
    manifest.write_text(json.dumps({
        "name": "multi-tc",
        "hf_id": "org/multi-tc",
        "testcases": [
            {"name": "plain", "prompt": "Hello"},
            {"name": "chat", "prompt": "Hello", "use_chat_template": True},
        ],
    }))
    model_named = {
        "model": "multi-tc",
        "catalog_profile": "multi-tc",
        "family": "gemma",
        "task": "text_continuation",
        "operation": "generate",
        "candidate": {"checkpoint": "org/multi-tc", "manifest": str(manifest)},
        "reference": {"backend": "reference", "model": "org/multi-tc"},
        "performance": {
            "suite": {
                "suite": "named-chat",
                "source": {"kind": "catalog_testcase", "profile": "multi-tc", "testcase": "chat"},
            }
        },
    }
    assert preflight._chat_template_requirements(model_named) == (True, False)
    model_all = {
        **model_named,
        "performance": {
            "suite": {
                "suite": "all-tc",
                "source": {"kind": "catalog_testcase", "profile": "multi-tc", "all_testcases": True},
            }
        },
    }
    assert preflight._chat_template_requirements(model_all) == (True, False)
