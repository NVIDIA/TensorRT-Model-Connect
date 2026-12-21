# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from pathlib import Path

import pytest

from trtmc_aiperf_qual import bundles, campaign, retention, selection
from trtmc_aiperf_qual.config import ConfigError, Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def _model(profile, checkpoint, task="text_generation"):
    return {"model": profile, "catalog_profile": profile, "task": task, "reference": {},
            "candidate": {"bundle": f"{profile}/{profile}.bundle", "checkpoint": checkpoint}}


def test_build_uses_the_catalog_manifest_or_a_descriptor_with_build_overrides(tmp_path):
    from trtmc_aiperf_qual.models import resolve_model

    environment = Environment({"repo": str(REPOSITORY), "bundle_root": str(tmp_path / "engines"),
                               "runtime_root": "/rt", "worker": "/rt/worker", "serve_python": "/py"})
    tiny = resolve_model("tinyllama-1.1b", environment)  # no build override: the catalog manifest as is
    command = bundles.build_command(environment, tiny, tmp_path / "tiny")
    assert command[:4] == ["/py", "-m", "trtmc_benchmark", "run"] and "--prepare-only" in command
    assert command[command.index("--model") + 1] == "tinyllama-1.1b" and "--manifest-root" in command
    assert command[command.index("--bundle-cache") + 1] == str(tmp_path / "engines")

    detr = resolve_model("detr-resnet-50", environment)  # a config/models build exception: its own bundle name
    assert detr["candidate"]["bundle"] == "detr-resnet-50-coco/detr-resnet-50.bundle"
    command = bundles.build_command(environment, detr, tmp_path / "detr")
    assert "--manifest-root" not in command
    descriptor = json.loads(Path(command[command.index("--model") + 1]).read_text())
    assert (descriptor["name"], descriptor["bundle"], descriptor["image_height"], descriptor["image_width"]) == (
        "detr-resnet-50-coco", "detr-resnet-50.bundle", 1333, 1333)
    image = Path(descriptor["testcases"][0]["test_image"])
    assert image.is_absolute() and image.is_file()  # catalog assets stay reachable from the descriptor

    # A model directory prepared in the reference environment replaces only the checkpoint: PersonaPlex FP8 builds
    # its own FP8 manifest from its base's prepared directory.
    prepared = tmp_path / "env/trtmc-reference/personaplex-model"
    prepared.mkdir(parents=True)
    for required_file in ("config.json", "system_prompt.npz", "NATM1.pt", "benchmark-capacity.json"):
        (prepared / required_file).write_text("{}\n")
    fp8 = resolve_model("personaplex-7b-fp8", environment)
    command = bundles.build_command(environment, fp8, tmp_path / "fp8", str(tmp_path / "env/bin/python"))
    descriptor = json.loads(Path(command[command.index("--model") + 1]).read_text())
    assert (descriptor["name"], descriptor["quantization"], descriptor["precision"]) == (
        "personaplex-7b-fp8", "fp8", "fp16")
    assert (descriptor["hf_id"], descriptor["hf_revision"]) == (str(prepared.resolve()), "")


def test_ensure_bundle_lets_trtmc_bench_decide_reuse_by_its_build_receipt(tmp_path, monkeypatch):
    environment = Environment({"repo": str(tmp_path), "bundle_root": str(tmp_path / "engines"),
                               "gpu_lock": str(tmp_path / "gpu.lock")})
    bundle = tmp_path / "engines/m/m.bundle"
    bundle.parent.mkdir(parents=True)
    bundle.write_text("x")
    receipt = bundle.with_suffix(".bundle.benchmark.json")
    receipt.write_text('{"identity": "a"}')
    keep = [sys.executable, "-c", "pass"]  # trtmc-bench found a matching receipt
    monkeypatch.setattr(bundles, "build_command", lambda *args: keep)
    assert bundles.ensure_bundle(environment, _model("m", "org/m"), tmp_path / "out")["status"] == "reused"
    rebuild = [sys.executable, "-c", f"import pathlib; pathlib.Path({str(receipt)!r}).write_text('{{\"identity\": \"b\"}}')"]
    monkeypatch.setattr(bundles, "build_command", lambda *args: rebuild)  # the identity changed: rebuilt
    assert bundles.ensure_bundle(environment, _model("m", "org/m"), tmp_path / "out")["status"] == "built"


def test_trtmc_bench_gets_the_qualification_build_time_limit(tmp_path, monkeypatch):
    environment = Environment({"repo": str(tmp_path), "bundle_root": str(tmp_path / "engines")})
    report = tmp_path / "limit.txt"
    probe = [sys.executable, "-c", "import os, pathlib, sys; "
             f"pathlib.Path({str(report)!r}).write_text(os.environ.get('TRTMC_BENCH_BUILD_TIMEOUT_S', '')); sys.exit(1)"]
    monkeypatch.setattr(bundles, "build_command", lambda *args: probe)
    bundles.ensure_bundle(environment, _model("m", "org/m"), tmp_path / "out")
    assert report.read_text() == str(bundles.BUILD_TIMEOUT_S)  # not trtmc-bench's own 1 h default
    environment = Environment({**environment.values, "build_env": {"TRTMC_BENCH_BUILD_TIMEOUT_S": "60"}})
    bundles.ensure_bundle(environment, _model("m", "org/m"), tmp_path / "out")
    assert report.read_text() == "60"  # an environment that states its own limit keeps it


def test_a_reference_model_directory_is_loaded_from_the_reference_environment(tmp_path, monkeypatch):
    from trtmc_aiperf_qual import services

    environment = Environment({"repo": str(tmp_path), "bundle_root": str(tmp_path / "engines"),
                               "serve_python": "python3", "ports": {"candidate": 9000, "reference": 9100}})
    model = {"catalog_profile": "p", "candidate": {"bundle": "p/p.bundle", "precision": "fp16"},
             "reference": {"model_directory": "trtmc-reference/p-int4", "model": "org/other", "revision": "abc"}}

    def refuse(command, **options):
        raise RuntimeError("not started")

    monkeypatch.setattr(services, "_port_free", lambda port: True)
    monkeypatch.setattr(services.subprocess, "Popen", refuse)
    python = tmp_path / "ref-envs/e/bin/python"
    with pytest.raises(RuntimeError, match="not started"):
        with services.serving(environment, model, "reference", tmp_path / "out", python=str(python)):
            pass
    command = json.loads((tmp_path / "out/command.json").read_text())
    assert command[command.index("--reference-model") + 1] == str(tmp_path / "ref-envs/e/trtmc-reference/p-int4")
    assert "--reference-revision" not in command  # the checkpoint's revision does not name a local directory
    with pytest.raises(services.ServiceError, match="reference environment"):  # nowhere to resolve it
        with services.serving(environment, model, "reference", tmp_path / "out2"):
            pass


def test_a_preparation_script_alone_gets_a_reference_environment(tmp_path, monkeypatch):
    from trtmc_aiperf_qual import services

    environment = Environment({"repo": str(tmp_path), "serve_python": "python3",
                               "reference_env_root": str(tmp_path / "envs")})
    seen = []

    def run(command, **options):
        seen.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps({"python": "/envs/e/bin/python"}) + "\n",
                                           stderr="")

    monkeypatch.setattr(services.subprocess, "run", run)
    prepared = {"catalog_profile": "p", "reference": {"prepare": "families/f/reference/prepare.py",
                                                      "prepare_inputs": ["families/f/scales", "families/f/q.py"]}}
    assert services.reference_python(environment, prepared) == "/envs/e/bin/python"
    assert "--prepare" in seen[0] and "--requirements" not in seen[0]
    inputs = [seen[0][index + 1] for index, value in enumerate(seen[0]) if value == "--prepare-input"]
    assert inputs == [str(tmp_path / "families/f/scales"), str(tmp_path / "families/f/q.py")]
    assert services.reference_python(environment, {"catalog_profile": "p", "reference": {}}) == "python3"
    assert len(seen) == 1  # nothing to prepare or install: the serving interpreter


def test_ensure_bundle_records_a_failed_build_under_the_gpu_lock(tmp_path, monkeypatch):
    environment = Environment({"repo": str(tmp_path), "bundle_root": str(tmp_path / "engines"),
                               "gpu_lock": str(tmp_path / "gpu.lock")})
    failing = [sys.executable, "-c", "import sys; print('step'); print('ValueError: boom'); sys.exit(3)"]
    monkeypatch.setattr(bundles, "build_command", lambda *args: failing)
    result = bundles.ensure_bundle(environment, _model("m", "org/m"), tmp_path / "out")
    assert (result["status"], result["exit"]) == ("failed", 3) and "boom" in result["reason"]
    assert Path(result["log"]).is_file() and (tmp_path / "gpu.lock").is_file()


@pytest.mark.parametrize("policy, category, deleted", [
    ("retain", "pass", False),
    ("delete_on_pass", "pass", True),
    ("delete_on_pass", "acc-issue", False),
    ("delete_unless_error", "acc-issue", True),
    ("delete_unless_error", "error", False),  # a harness failure is rerun: keep its bundle
    ("delete_unless_error", "build-failed", False),
])
def test_bundle_retention_policy(policy, category, deleted):
    assert retention.should_delete_bundle(policy, category) is deleted


def test_only_bundles_the_run_built_are_deleted_by_delete_built_unless_error():
    assert retention.should_delete_bundle("delete_built_unless_error", "acc-issue", built=True)
    assert not retention.should_delete_bundle("delete_built_unless_error", "pass", built=False)  # it existed before
    assert not retention.should_delete_bundle("delete_built_unless_error", "error", built=True)


def test_retention_policies_are_validated():
    assert retention.policies(Environment({})) == ("retain", "retain")
    with pytest.raises(ConfigError):
        retention.policies(Environment({"retention": {"bundle": "delete_sometimes"}}))
    with pytest.raises(ConfigError, match="hf_hub_cache"):
        retention.policies(Environment({"retention": {"hf_cache": "delete_unused"}}))


def test_temporary_cleanup_preserves_evidence_and_error_diagnostics(tmp_path):
    out = tmp_path / "result"
    scratch = out / "artifacts/geneval-candidate/scratch"
    scratch.mkdir(parents=True)
    (scratch / "output.npy").write_bytes(b"large output")
    (scratch / "worker.stderr.log").write_text("diagnostic")
    (scratch / "_worker").mkdir()
    (scratch / "_worker/worker.stderr.log").write_text("real worker diagnostic")
    (scratch.parent / "records.jsonl").write_text("original responses")
    (out / "report.json").write_text("scores")
    env = Environment({"retention": {"temporary_files": "delete_unless_error"}})
    assert retention.cleanup_temporary(env, out, "error")["status"] == "retained"
    assert scratch.is_dir()
    receipt = retention.cleanup_temporary(env, out, "acc-issue")
    assert receipt["status"] == "deleted" and receipt["bytes"] > 0
    assert not scratch.exists()
    assert (scratch.parent / "worker.stderr.log").read_text() == "diagnostic"
    assert (scratch.parent / "_worker/worker.stderr.log").read_text() == "real worker diagnostic"
    assert (scratch.parent / "records.jsonl").read_text() == "original responses"
    assert (out / "report.json").read_text() == "scores"


def test_temporary_cleanup_rejects_external_symlinks(tmp_path):
    outside = tmp_path / "weights"
    outside.mkdir()
    (outside / "checkpoint").write_text("raw weights")
    out = tmp_path / "result"
    (out / "artifacts/native").mkdir(parents=True)
    (out / "artifacts/native/scratch").symlink_to(outside, target_is_directory=True)
    env = Environment({"retention": {"temporary_files": "delete_unless_error"}})
    with pytest.raises(ConfigError, match="scratch"):
        retention.cleanup_temporary(env, out, "pass")
    assert (outside / "checkpoint").is_file()


def test_delete_bundle_removes_only_the_model_directory_under_the_bundle_root(tmp_path):
    root = tmp_path / "engines"
    (root / "m").mkdir(parents=True)
    (root / "m/m.bundle").write_bytes(b"12345")
    (root / "other").mkdir()
    (tmp_path / "outside").mkdir()
    environment = Environment({"bundle_root": str(root)})
    assert retention.delete_bundle(environment, _model("m", "org/m")) == {
        "status": "deleted", "path": str(root / "m"), "bytes": 5}
    assert not (root / "m").exists() and (root / "other").is_dir()
    assert retention.delete_bundle(environment, _model("m", "org/m"))["status"] == "absent"
    for bundle in ("../outside/x.bundle", "x.bundle"):  # escapes the root / would remove the root itself
        with pytest.raises(ConfigError):
            retention.delete_bundle(environment, {"candidate": {"bundle": bundle}})
    assert (tmp_path / "outside").is_dir() and root.is_dir()


def test_delete_checkpoint_removes_one_repository_from_the_hub_cache(tmp_path):
    hub = tmp_path / "hub"
    repo = hub / "models--org--a"
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs/x").write_bytes(b"12345")
    (repo / "snapshots/rev").mkdir(parents=True)
    (repo / "snapshots/rev/x").symlink_to(repo / "blobs/x")
    (hub / "models--org--b").mkdir()
    (hub / ".locks/models--org--a").mkdir(parents=True)
    assert retention.delete_checkpoint(hub, "org/a") == {"status": "deleted", "repo": "org/a", "bytes": 5}
    assert not repo.exists() and not (hub / ".locks/models--org--a").exists() and (hub / "models--org--b").is_dir()
    assert retention.delete_checkpoint(hub, "org/a")["status"] == "absent"
    for bad in ("../org/a", "org/..", "/abs/path", "a/b/c", ""):
        with pytest.raises(ConfigError):
            retention.delete_checkpoint(hub, bad)


def test_profiles_sharing_a_checkpoint_run_together_and_shards_keep_them_together():
    models = [_model("c", "org/c"), _model("a-fp8", "org/a"), _model("b", "org/b"), _model("a-fp16", "org/a")]
    assert [m["model"] for m in campaign.order(models)] == ["a-fp16", "a-fp8", "b", "c"]
    assert [m["model"] for m in campaign.shard(models, 0, 2)] == ["a-fp16", "a-fp8", "c"]
    assert [m["model"] for m in campaign.shard(models, 1, 2)] == ["b"]


def _record_runs(monkeypatch, events, category="pass"):
    def run_one(environment, model, out):
        events.append(("run", model["model"]))
        return {"profile": model["model"], "category": category}

    monkeypatch.setattr(campaign, "run_one", run_one)
    monkeypatch.setattr(retention, "delete_checkpoint",
                        lambda hub, repo: events.append(("delete", repo)) or {"status": "deleted"})


def test_run_all_deletes_a_checkpoint_after_the_last_profile_using_it(tmp_path, monkeypatch):
    events = []
    _record_runs(monkeypatch, events, category="pass")
    environment = Environment({"hf_hub_cache": str(tmp_path / "hub"), "retention": {"hf_cache": "delete_unused"}})
    models = [_model("a-fp16", "org/a"), _model("b", "org/b"), _model("a-fp8", "org/a")]
    records = campaign.run_all(environment, models, tmp_path / "out", prefetch_next=False)
    assert events == [("run", "a-fp16"), ("run", "a-fp8"), ("delete", "org/a"), ("run", "b"), ("delete", "org/b")]
    assert [record["profile"] for record in records] == ["a-fp16", "a-fp8", "b"]
    logged = [json.loads(line) for line in (tmp_path / "out/campaign.jsonl").read_text().splitlines()]
    assert logged[1]["checkpoints_deleted"] == [{"status": "deleted"}]


def test_run_all_keeps_shared_checkpoint_when_any_profile_had_a_framework_error(tmp_path, monkeypatch):
    events = []
    _record_runs(monkeypatch, events, category="error")
    def run_one(environment, model, out):
        events.append(("run", model["model"]))
        return {"category": "error" if model["model"] == "a-fp16" else "pass"}
    monkeypatch.setattr(campaign, "run_one", run_one)
    env = Environment({"hf_hub_cache": str(tmp_path / "hub"), "retention": {"hf_cache": "delete_unused"}})
    campaign.run_all(env, [_model("a-fp16", "org/a"), _model("a-fp8", "org/a")],
                     tmp_path / "out", prefetch_next=False)
    assert events == [("run", "a-fp16"), ("run", "a-fp8")]


def test_run_all_keeps_checkpoints_by_default(tmp_path, monkeypatch):
    events = []
    _record_runs(monkeypatch, events)
    campaign.run_all(Environment({}), [_model("a", "org/a")], tmp_path / "out", prefetch_next=False)
    assert events == [("run", "a")]


def test_run_all_resumes_only_results_of_the_same_run_key(tmp_path, monkeypatch):
    events = []

    def run_one(environment, model, out):  # what campaign.run_one leaves behind: the run key and a report
        events.append(("run", model["model"]))
        out.mkdir(parents=True, exist_ok=True)
        (out / campaign.RUN_KEY).write_text(campaign.run_key(environment, model) + "\n")
        (out / "report.json").write_text(json.dumps({"verdict": {"category": "pass"}}))
        return {"profile": model["model"], "category": "pass"}

    monkeypatch.setattr(campaign, "run_one", run_one)
    done = tmp_path / "out/a"
    done.mkdir(parents=True)
    (done / "report.json").write_text(json.dumps({"verdict": {"category": "pass"}}))
    models = [_model("a", "org/a"), _model("b", "org/b")]
    campaign.run_all(Environment({}), models, tmp_path / "out", prefetch_next=False)
    assert events == [("run", "a"), ("run", "b")]  # no run key: an older harness's result is rerun
    events.clear()
    campaign.run_all(Environment({}), models, tmp_path / "out", prefetch_next=False)
    assert events == []  # same configuration, harness, and mode: resumed
    campaign.run_all(Environment({"smoke": True}), models[:1], tmp_path / "out", prefetch_next=False)
    assert events == [("run", "a")]  # a smoke result never stands in for a formal one, nor the reverse
    campaign.run_all(Environment({"smoke": True}), models[:1], tmp_path / "out", rerun=True, prefetch_next=False)
    assert events[-1] == ("run", "a") and len(events) == 2


def _stub_phases(monkeypatch, *, build="built", qualify=None):
    monkeypatch.setattr(campaign, "reference_python", lambda environment, model: "/py")
    monkeypatch.setattr(campaign, "prefetch", lambda environment, model: None)
    monkeypatch.setattr(campaign.bundles, "ensure_bundle",
                        lambda environment, model, out, python=None: {"status": build, "reason": "ValueError: boom"})
    monkeypatch.setattr(campaign, "qualify", qualify or (lambda model, environment, out: {
        "verdict": {"category": "acc-issue", "acc": "fail", "perf": "green"}}))
    deleted = []
    monkeypatch.setattr(retention, "delete_bundle",
                        lambda environment, model: deleted.append(model["model"]) or {"status": "deleted"})
    return deleted


def test_run_one_builds_qualifies_and_applies_the_bundle_policy(tmp_path, monkeypatch):
    deleted = _stub_phases(monkeypatch)
    environment = Environment({"retention": {"bundle": "delete_unless_error"}})
    record = campaign.run_one(environment, _model("m", "org/m"), tmp_path / "m")
    assert (record["category"], record["bundle_deleted"]) == ("acc-issue", {"status": "deleted"}) and deleted == ["m"]
    assert json.loads((tmp_path / "m/build.json").read_text())["status"] == "built"


def test_build_capacity_resolution_does_not_change_the_resume_configuration(tmp_path, monkeypatch):
    _stub_phases(monkeypatch)
    model = _model("m", "org/m")
    model["candidate"]["max_sequence_length"] = 256
    environment = Environment({})
    key = campaign.run_key(environment, model)

    def build(environment, resolved, out, python=None):
        resolved["candidate"]["max_sequence_length"] = 257
        return {"status": "built"}

    def qualify(resolved, environment, out):
        assert resolved["candidate"]["max_sequence_length"] == 257
        (out / "report.json").write_text(json.dumps({"verdict": {"category": "pass"}}))
        return {"verdict": {"category": "pass"}}

    monkeypatch.setattr(campaign.bundles, "ensure_bundle", build)
    monkeypatch.setattr(campaign, "qualify", qualify)
    campaign.run_one(environment, model, tmp_path / "out")
    assert model["candidate"]["max_sequence_length"] == 256
    assert campaign.run_key(environment, model) == key
    assert campaign._finished(tmp_path / "out", key) == "pass"


@pytest.mark.parametrize("acc, complete, timed, delete", [
    ("pass", True, True, True),
    ("pass", False, True, False),
    ("pass", True, False, False),
    ("inconclusive", True, True, False),
    ("fail", True, True, False),
])
def test_delete_on_pass_uses_the_benchmark_verdict(tmp_path, monkeypatch, acc, complete, timed, delete):
    from trtmc_aiperf_qual import judge

    result = {"performance_source": "quality", "accuracy": [{"suite": "mmlu-0shot", "status": acc}],
              "performance": [{"kind": "natural_dataset", "request": "mmlu-0shot", "gate": False,
                               "complete": complete, "candidate": {"p50_ms": 10 if timed else None},
                               "reference": {"p50_ms": 12}}]}
    verdict = judge.verdict(result, expected_suites=["mmlu-0shot"], expected_modes=0)
    deleted = _stub_phases(monkeypatch, qualify=lambda *args: {"verdict": verdict})
    environment = Environment({"retention": {"bundle": "delete_on_pass"}})
    record = campaign.run_one(environment, _model("m", "org/m"), tmp_path / "m")
    assert deleted == (["m"] if delete else [])
    assert record["category"] == verdict["category"]  # retention never rewrites the reported verdict
    assert ("bundle_deleted" in record) is delete


def _named_as_given(monkeypatch):
    """A run of the named profiles as given (selection is tested on its own): these environments have no catalog."""
    monkeypatch.setattr("trtmc_aiperf_qual.selection.machine_run_list",
                        lambda environment, names=None, ignore_exclusions=False: (list(names or []), []))


@pytest.mark.parametrize("acc, complete, timed, expected_code", [
    ("pass", True, True, 0),
    ("pass", False, True, 1),
    ("pass", True, False, 1),
    ("inconclusive", True, True, 1),
    ("fail", True, True, 1),
])
def test_run_cli_accepts_complete_benchmark_measurements_without_rewriting_verdict(
        tmp_path, monkeypatch, capsys, acc, complete, timed, expected_code):
    from trtmc_aiperf_qual import cli, judge, models, report

    result = {"model": "m", "task": "text_generation", "provenance": {},
              "performance_source": "quality", "accuracy": [{"suite": "mmlu-0shot", "status": acc}],
              "performance": [{"kind": "natural_dataset", "request": "mmlu-0shot", "gate": False,
                               "complete": complete, "candidate": {"p50_ms": 10 if timed else None},
                               "reference": {"p50_ms": 12}}]}
    result["verdict"] = judge.verdict(result, expected_suites=["mmlu-0shot"], expected_modes=0)

    def qualify(model, environment, out):
        report.write_report(out, result)
        return result

    deleted = _stub_phases(monkeypatch, qualify=qualify)
    _named_as_given(monkeypatch)
    monkeypatch.setattr(campaign, "warm_selections", lambda *args: None)
    environment = Environment({"retention": {"bundle": "delete_on_pass", "temporary_files": "delete_on_pass"}})
    monkeypatch.setattr(cli, "load_environment", lambda path: environment)
    monkeypatch.setattr(models, "resolve_model", lambda *args: _model("m", "org/m"))
    out = tmp_path / "m"
    scratch = out / "artifacts/native/scratch"
    original_report = out / "report.json"

    def build(environment, model, directory, python):
        scratch.mkdir(parents=True)
        (scratch / "output.npy").write_bytes(b"generated output")
        return {"status": "built"}

    monkeypatch.setattr(bundles, "ensure_bundle", build)
    code = cli.main(["run", "--profile", "m", "--environment", str(tmp_path / "env.yaml"), "--out", str(out)])

    assert code == expected_code
    record = json.loads(capsys.readouterr().out)
    assert {key: record[key] for key in ("category", "acc", "perf", "lights")} == result["verdict"]
    assert json.loads(original_report.read_text())["verdict"] == result["verdict"]
    assert campaign._finished(out) == result["verdict"]["category"]
    assert deleted == (["m"] if expected_code == 0 else [])
    assert scratch.exists() is (expected_code != 0)


def test_run_one_records_build_failures_and_keeps_errored_bundles(tmp_path, monkeypatch):
    deleted = _stub_phases(monkeypatch, build="failed", qualify=lambda *a: pytest.fail("must not qualify"))
    environment = Environment({"retention": {"bundle": "delete_unless_error"}})
    record = campaign.run_one(environment, _model("m", "org/m"), tmp_path / "m")
    assert record["category"] == "build-failed" and "boom" in record["reason"] and deleted == []

    def crash(model, environment, out):
        raise RuntimeError("reference environment failed")

    deleted = _stub_phases(monkeypatch, qualify=crash)
    record = campaign.run_one(environment, _model("m", "org/m"), tmp_path / "m2")
    assert record["category"] == "error" and "reference environment failed" in record["reason"] and deleted == []


@pytest.mark.parametrize("record, expected_code", [
    ({"category": "pass"}, 0),
    ({"category": "smoke-pass"}, 0),
    ({"category": "measured"}, 1),
    ({"category": "measured", "acc": "n/a", "perf": "measured"}, 1),
    ({"category": "measured", "acc": "pass", "perf": "green"}, 1),
    ({"category": "error", "acc": "pass", "perf": "measured"}, 1),
    ({"category": "build-failed"}, 1),
    ({"category": "smoke-fail"}, 1),
    ({"category": "perf-issue"}, 1),
])
def test_run_cli_exit_codes_require_a_supported_success_outcome(tmp_path, monkeypatch, capsys, record, expected_code):
    from trtmc_aiperf_qual import cli, models

    _named_as_given(monkeypatch)
    monkeypatch.setattr(cli, "load_environment", lambda path: Environment({}))
    monkeypatch.setattr(models, "resolve_model", lambda *args: _model("m", "org/m"))
    monkeypatch.setattr(campaign, "run_one", lambda *args: record)

    assert cli.main(["run", "--profile", "m", "--environment", str(tmp_path / "env.yaml"),
                     "--out", str(tmp_path)]) == expected_code
    assert json.loads(capsys.readouterr().out) == {"report": str(tmp_path / "report.md"), **record}


TIMED = {"reference": {"p50_ms": 9.0}}


@pytest.mark.parametrize("accuracy, perf, expected", [
    ([{"native": {"mode": "compile"}}], [{"reference_mode": "compile", "light": "green", **TIMED}], "compile"),
    ([{"native": {"mode": "eager"}}], [], "eager"),  # configured or pinned
    ([{"native": {"mode": "eager", "compile_fallback": "Dynamo recompile limit"}}], [], "eager (compile failed)"),
    ([], [{"reference_mode": "eager", "configured_mode": "compile", "light": "green", **TIMED}],
     "eager (compile failed)"),
    ([{"native": {"mode": "compile"}}], [{"reference_mode": "compile+eager", "light": "green", **TIMED}],
     "compile, eager"),
    ([], [{"reference_mode": "eager", "light": "n/a", **TIMED}], "—"),
    # Accuracy errored, but the natural-dataset Perf shows eager answering after a failed compile.
    ([{"status": "error", "native": {"mode": "compile"}}],
     [{"reference_mode": "eager", "light": "informational", "compile_fallback": "Dynamo recompile limit", **TIMED}],
     "eager (compile failed)"),
    # The native side never answered: an errored entry, or a Perf row without native timings.
    ([{"status": "error", "native": {"mode": "eager"}}], [{"reference_mode": "eager", "light": "informational",
                                                          "reference": {"p50_ms": None}}], "—"),
])
def test_native_mode_names_compile_eager_or_a_failed_compile(accuracy, perf, expected):
    assert campaign.native_mode({"accuracy": accuracy, "perf": perf}) == expected


def test_summary_counts_and_lists_the_native_mode_of_each_model(tmp_path):
    from trtmc_aiperf_qual import report_html

    for name, mode in (("a", "compile"), ("b", "compile"), ("c", "eager")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "report.json").write_text(json.dumps({
            "task": "t", "verdict": {"category": "pass"},
            "accuracy": [{"suite": "s", "status": "pass", "native": {"mode": mode}}], "performance": []}))
    text, _ = campaign.summary([tmp_path])
    assert "Native mode (torch.compile by default; eager where pinned or where compile failed): compile 2, eager 1." in text
    assert f"| Green | c | t | eager | {tmp_path.name} |" in text
    rows, counts, rank = campaign.collect([tmp_path])
    page = report_html.render(rows, counts, rank, tmp_path / "summary.html").read_text()
    assert "<th>Native mode</th>" in page and "compile 2, eager 1" in page and "<td>eager</td>" in page


def test_summary_merges_result_roots(tmp_path):
    first = tmp_path / "gb300-1/a"
    first.mkdir(parents=True)
    (first / "report.json").write_text(json.dumps({
        "task": "text_generation", "verdict": {"category": "pass"},
        "accuracy": [{"suite": "mmlu", "passed": 10, "samples": 10, "required_passes": 9}],
        "performance": [{"reference_mode": "eager", "light": "green", "speedup": 2.5,
                            "candidate": {"p50_ms": 4.0}, "reference": {"p50_ms": 10.0}}]}))
    failed = tmp_path / "gb300-2/b"
    failed.mkdir(parents=True)
    (failed / "build.json").write_text(json.dumps({"task": "classification", "status": "failed",
                                                   "reason": "error: checkpoint is gated"}))
    text, counts = campaign.summary([tmp_path / "gb300-1", tmp_path / "gb300-2"])
    assert counts == {"pass": 1, "build-failed": 1}
    assert "| Green | a | text_generation | eager | gb300-1 | mmlu: 10/10 within tolerance | eager: TRTMC 4.0 ms · native 10.0 ms |" in text
    assert "| White | b | classification | — | gb300-2 |" in text and "checkpoint is gated" in text
    assert "1 pass (Green + conclusive Yellow)" in text and "| White | 1 |" in text


CATALOG = [selection.Profile("qwen3-0.6b-fp16", "text_generation", "Qwen/Qwen3-0.6B", None),
           selection.Profile("qwen36-27b", "text_generation", "Qwen/Qwen3.6-27B", None),
           selection.Profile("flux-2-dev", "image_generation", "black-forest-labs/FLUX.2-dev", None),
           selection.Profile("flux-2-dev-fp8", "image_generation", "black-forest-labs/FLUX.2-dev", None)]


def _names(profiles):
    return [profile.name for profile in profiles]


def test_machine_model_list_includes_all_by_default_and_excludes_with_reasons():
    selected, excluded = selection.select({}, CATALOG)
    assert _names(selected) == _names(CATALOG) and excluded == []
    config = {"exclude": [{"profile": "flux-2-dev*", "reason": "does not fit in 80 GB"}]}
    selected, excluded = selection.select(config, CATALOG)
    assert _names(selected) == ["qwen3-0.6b-fp16", "qwen36-27b"]
    assert excluded == [{"profile": "flux-2-dev", "task": "image_generation", "reason": "does not fit in 80 GB",
                         "source": "environment"},
                        {"profile": "flux-2-dev-fp8", "task": "image_generation", "reason": "does not fit in 80 GB",
                         "source": "environment"}]


def test_machine_model_list_include_accepts_names_and_patterns():
    selected, excluded = selection.select({"include": ["qwen*", "flux-2-dev"]}, CATALOG)
    assert _names(selected) == ["qwen3-0.6b-fp16", "qwen36-27b", "flux-2-dev"]
    assert excluded == [{"profile": "flux-2-dev-fp8", "task": "image_generation", "reason": "not in models.include",
                         "source": "environment"}]


def test_machine_model_list_excludes_checkpoints_above_the_size_limit():
    sizes = {"Qwen/Qwen3-0.6B": 1.2, "Qwen/Qwen3.6-27B": 54.0, "black-forest-labs/FLUX.2-dev": None}
    selected, excluded = selection.select({"max_checkpoint_gib": 30}, CATALOG,
                                          size_gib=lambda profile: sizes[profile.checkpoint])
    assert _names(selected) == ["qwen3-0.6b-fp16", "flux-2-dev", "flux-2-dev-fp8"]  # unknown sizes are kept
    assert excluded == [{"profile": "qwen36-27b", "task": "text_generation",
                         "reason": "checkpoint 54 GiB > models.max_checkpoint_gib 30", "source": "environment"}]


def test_a_catalog_exclusion_leaves_the_profile_out_of_every_machines_list():
    """config/tasks.yaml or config/exclusions.yaml: no machine runs the profile, whatever its list includes."""
    reason = "its catalog testcase has no prompt, so no request can be built"
    declared = selection.Profile("p", "vision_language_generation", "Org/p", None, reason, "config/exclusions.yaml")
    selected, excluded = selection.select({}, [*CATALOG, declared])
    assert _names(selected) == _names(CATALOG)
    assert excluded == [{"profile": "p", "task": "vision_language_generation", "reason": reason,
                         "source": "config/exclusions.yaml"}]
    # A machine whose list does not include it still records the catalog's reason.
    _, excluded = selection.select({"include": ["qwen3-0.6b-fp16"]}, [*CATALOG, declared])
    assert {item["profile"]: item["source"] for item in excluded}["p"] == "config/exclusions.yaml"


def test_the_catalog_excludes_profiles_without_task_defaults_then_those_config_exclusions_lists(tmp_path):
    import yaml

    from trtmc_aiperf_qual.config import CONFIG_ROOT

    import shutil

    tasks = yaml.safe_load((CONFIG_ROOT / "tasks.yaml").read_text())
    del tasks["tasks"]["text_continuation"]
    root = tmp_path / "config"
    shutil.copytree(CONFIG_ROOT / "models", root / "models")  # flux-2-dev states its image controls there
    (root / "tasks.yaml").write_text(yaml.safe_dump(tasks))
    (root / "exclusions.yaml").write_text("exclude:\n  - {profile: flux-schnell, reason: a stated gap}\n"
                                          "  - {profile: qwen3-0.6b-fp16, reason: never reached}\n")
    profiles = {profile.name: profile for profile in selection.catalog(REPOSITORY, root=root)}
    assert (profiles["qwen3-0.6b-fp16"].excluded, profiles["qwen3-0.6b-fp16"].source) == (
        "no Task defaults for 'text_continuation'", "config/tasks.yaml")
    assert (profiles["flux-schnell"].excluded, profiles["flux-schnell"].source) == ("a stated gap",
                                                                                  "config/exclusions.yaml")
    assert profiles["flux-2-dev"].excluded is None


@pytest.mark.parametrize("text, message", [
    ("include: [a]\n", "holds only exclude"),
    ("exclude: [{profile: a}]\n", "list of {profile, reason}"),
    ("exclude: [{profile: a, reason: ' '}]\n", "list of {profile, reason}"),
    ("exclude: [{profile: a, reason: r, note: n}]\n", "list of {profile, reason}"),
])
def test_config_exclusions_are_validated(tmp_path, text, message):
    from trtmc_aiperf_qual.config import exclusions

    (tmp_path / "exclusions.yaml").write_text(text)
    with pytest.raises(ConfigError, match=message.replace("{", r"\{").replace("}", r"\}")):
        exclusions(tmp_path)
    (tmp_path / "exclusions.yaml").write_text("exclude:\n")
    assert exclusions(tmp_path) == []


def test_every_config_exclusion_names_ready_catalog_profiles():
    import fnmatch

    from trtmc_aiperf_qual.config import exclusions

    names = [profile.name for profile in selection.catalog(REPOSITORY)]
    for rule in exclusions():
        assert [name for name in names if fnmatch.fnmatchcase(name, rule["profile"])], rule


def test_a_profile_configuration_cannot_exclude_the_profile(tmp_path):
    from trtmc_aiperf_qual.models import profile_override

    definition = tmp_path / "config/models/p.yaml"
    definition.parent.mkdir(parents=True)
    definition.write_text("exclude: no request can be built\n")
    with pytest.raises(ConfigError, match="config/exclusions.yaml"):
        profile_override("p", root=tmp_path / "config")


def test_named_profiles_replace_the_machines_include_but_keep_its_exclusions():
    excluded_here = selection.Profile("p", "vision_language_generation", "Org/p", None, "no prompt",
                                      "config/exclusions.yaml")
    profiles = [*CATALOG, excluded_here]
    config = {"include": ["qwen3-0.6b-fp16"], "exclude": [
        {"profile": "flux-2-dev*", "reason": "128 GB", "source": "config/platforms/small.yaml"}]}
    names, excluded = selection.run_list(config, profiles, ["p", "qwen36-27b", "flux-*", "qwen3-0.6b-fp16", "gone"],
                                         size_gib=lambda profile: None)
    # Named profiles run in the given order (a pattern's in catalog order); one that is no ready catalog profile
    # is passed on, and its run reports the configuration error.
    assert names == ["qwen36-27b", "qwen3-0.6b-fp16", "gone"]
    assert [(item["profile"], item["source"]) for item in excluded] == [
        ("p", "config/exclusions.yaml"), ("flux-2-dev", "config/platforms/small.yaml"),
        ("flux-2-dev-fp8", "config/platforms/small.yaml")]
    # --ignore-exclusions: every named profile, as named.
    assert selection.run_list(config, profiles, ["p", "flux-*"], ignore_exclusions=True) == (
        ["p", "flux-2-dev", "flux-2-dev-fp8"], [])
    with pytest.raises(ConfigError, match="--ignore-exclusions applies to the profiles named with --profile"):
        selection.run_list(config, profiles, None, ignore_exclusions=True)
    # Without names, the machine's list.
    assert selection.run_list(config, profiles, size_gib=lambda profile: None)[0] == ["qwen3-0.6b-fp16"]


def test_a_named_run_leaves_an_excluded_profile_out_unless_told_to_ignore_the_exclusions(tmp_path, monkeypatch, capsys):
    from trtmc_aiperf_qual import cli, models

    excluded_here = selection.Profile("p", "text_generation", "Org/p", None, "random weights", "config/exclusions.yaml")
    monkeypatch.setattr(cli, "load_environment", lambda path: Environment({"repo": str(tmp_path)}))
    monkeypatch.setattr(selection, "catalog", lambda repository: [*CATALOG, excluded_here])
    monkeypatch.setattr(models, "resolve_model", lambda name, environment: _model(name, f"org/{name}"))
    ran = []
    monkeypatch.setattr(campaign, "run_one", lambda environment, model, out: ran.append(model["model"]) or
                        {"category": "pass"})
    run = ["run", "--profile", "p", "--environment", str(tmp_path / "env.yaml"), "--out", str(tmp_path / "p")]

    assert cli.main(run) == 2 and ran == []
    assert "p is excluded (config/exclusions.yaml): random weights; --ignore-exclusions" in capsys.readouterr().err
    assert cli.main([*run, "--ignore-exclusions"]) == 0 and ran == ["p"]
    capsys.readouterr()

    batch = []
    monkeypatch.setattr(campaign, "run_all", lambda environment, models, out_root, **kwargs: batch.extend(
        model["model"] for model in models) or [])
    out = tmp_path / "out"
    named = ["run-all", "--environment", str(tmp_path / "env.yaml"), "--out-root", str(out),
             "--profile", "p", "--profile", "qwen3-*"]
    assert cli.main(named) == 0 and batch == ["qwen3-0.6b-fp16"]
    assert json.loads((out / campaign.EXCLUSIONS).read_text()) == [
        {"profile": "p", "task": "text_generation", "reason": "random weights", "source": "config/exclusions.yaml"}]
    assert json.loads((out / campaign.PLAN).read_text())["selected"] == ["qwen3-0.6b-fp16"]
    batch.clear()
    assert cli.main([*named, "--ignore-exclusions", "--rerun"]) == 0 and batch == ["p", "qwen3-0.6b-fp16"]
    assert cli.main(["run-all", "--environment", str(tmp_path / "env.yaml"), "--out-root", str(out),
                     "--ignore-exclusions"]) == 2
    assert "--ignore-exclusions applies to the profiles named with --profile" in capsys.readouterr().err


def test_the_vision_language_profiles_whose_catalog_cases_gained_a_request_are_qualified():
    """Their catalog cases now carry a prompt and an image, so no definition excludes them any more."""
    declared_here = {profile.name: profile.excluded for profile in selection.catalog(REPOSITORY)}
    for name in ("qwen35-moe-gptq-edge", "qwen3-0.6b-fp16"):
        assert declared_here[name] is None, name


def test_an_unreadable_profile_definition_is_an_error_of_that_profile_alone(tmp_path):
    """A malformed definition raises ConfigError, which the catalog listing and a campaign's other profiles survive."""
    from trtmc_aiperf_qual.models import profile_override

    definition = tmp_path / "config/models/p.yaml"
    definition.parent.mkdir(parents=True)
    definition.write_text("reference: [unclosed\n")
    with pytest.raises(ConfigError, match="p.yaml"):
        profile_override("p", root=tmp_path / "config")
    definition.write_text("- a list\n")
    with pytest.raises(ConfigError, match="must contain a mapping"):
        profile_override("p", root=tmp_path / "config")


@pytest.mark.parametrize("config, message", [
    ({"exclude": [{"profile": "flux-2-dev"}]}, "reason"),
    ({"include": ["qwen3-0.6b-fp61"]}, "matches no ready catalog profile"),
    ({"include": "some"}, "include"),
    ({"exclude": "flux-2-dev"}, "exclude"),
    ({"max_checkpoint_gib": "big"}, "max_checkpoint_gib"),
    ({"exlude": []}, "unknown"),
])
def test_machine_model_list_is_validated(config, message):
    with pytest.raises(ConfigError, match=message):
        selection.select(config, CATALOG)


def _platform(root, name, text):
    (root / "platforms").mkdir(parents=True, exist_ok=True)
    (root / "platforms" / f"{name}.yaml").write_text(text)


def test_a_platforms_exclusions_follow_the_machines_own_and_its_deadlines_yield_to_the_machines(tmp_path):
    from trtmc_aiperf_qual.config import load_environment

    _platform(tmp_path / "config", "small", "models:\n  exclude:\n    - {profile: flux-2-dev*, reason: 128 GB}\n"
                                            "deadlines: {qwen36-27b: 86400, flux-2-dev: 7200}\n")
    path = tmp_path / "machine.yaml"
    path.write_text("platform: small\nrepo: /repo\nmodels:\n  include: all\n  exclude:\n"
                    "    - {profile: qwen36-27b, reason: no root here}\ndeadlines: {qwen36-27b: 3600}\n")
    environment = load_environment(path, root=tmp_path / "config")
    assert environment.values["platform"] == "small" and environment.values["repo"] == "/repo"
    assert environment.values["models"] == {"include": "all", "exclude": [
        {"profile": "qwen36-27b", "reason": "no root here"},
        {"profile": "flux-2-dev*", "reason": "platform small: 128 GB", "source": "config/platforms/small.yaml"}]}
    assert environment.values["deadlines"] == {"qwen36-27b": 3600, "flux-2-dev": 7200}
    selected, excluded = selection.select(environment.values["models"], CATALOG)
    assert _names(selected) == ["qwen3-0.6b-fp16"]
    assert [item["reason"] for item in excluded] == ["no root here", "platform small: 128 GB", "platform small: 128 GB"]
    assert [item["source"] for item in excluded] == ["environment", *["config/platforms/small.yaml"] * 2]


def test_an_environment_without_a_platform_is_read_as_written(tmp_path):
    from trtmc_aiperf_qual.config import load_environment

    path = tmp_path / "machine.yaml"
    path.write_text("repo: /repo\nmodels: {include: all}\n")
    assert load_environment(path, root=tmp_path / "config").values == {"repo": "/repo", "models": {"include": "all"}}


@pytest.mark.parametrize("platform, machine, message", [
    (None, "platform: other\n", "unknown platform 'other'; config/platforms has: small"),
    ("models: {include: [qwen*]}\n", "platform: small\n", "models may only hold exclude"),
    ("models: {exclude: [{profile: flux-2-dev}]}\n", "platform: small\n", "list of {profile, reason}"),
    ("models: {exclude: [{profile: flux-2-dev, reason: ' '}]}\n", "platform: small\n", "list of {profile, reason}"),
    ("deadlines: {flux-2-dev: 0}\n", "platform: small\n", "positive seconds"),
    ("retention: {bundle: retain}\n", "platform: small\n", "unknown keys retention"),
    ("models: {exclude: []}\n", "platform: small\nmodels: {exclude: flux-2-dev}\n", "must be a list"),
])
def test_a_platform_and_its_use_are_validated(tmp_path, platform, machine, message):
    from trtmc_aiperf_qual.config import load_environment

    _platform(tmp_path / "config", "small", platform or "models: {exclude: []}\n")
    path = tmp_path / "machine.yaml"
    path.write_text(machine)
    with pytest.raises(ConfigError, match=message.replace("{", r"\{").replace("}", r"\}")):
        load_environment(path, root=tmp_path / "config")


def test_every_platform_of_the_repository_loads_and_names_ready_catalog_profiles():
    from trtmc_aiperf_qual.config import platforms, with_platform

    names = {profile.name for profile in selection.catalog(REPOSITORY)}
    assert {"gb300", "dgx-spark", "jetson-thor"} <= set(platforms())
    for platform in platforms():
        values = with_platform({"platform": platform})
        for rule in values["models"]["exclude"]:
            assert rule["profile"] in names and rule["reason"].startswith(f"platform {platform}: "), rule
        assert set(values["deadlines"]) <= names, platform


def test_summary_omits_exclusions_but_keeps_an_actual_result_from_another_host(tmp_path):
    root = tmp_path / "gb300-1"
    campaign.write_exclusions(root, [{"profile": "flux-2-dev", "task": "image_generation", "reason": "80 GB GPU"},
                                     {"profile": "qwen36-27b", "task": "text_generation", "reason": "80 GB GPU"}])
    other = tmp_path / "gb300-2/qwen36-27b"
    other.mkdir(parents=True)
    (other / "report.json").write_text(json.dumps({"task": "text_generation", "verdict": {"category": "pass"}}))
    text, counts = campaign.summary([tmp_path / "gb300-2", root])
    assert counts == {"pass": 1}
    assert "flux-2-dev" not in text and "1 models" in text
    assert "| Green | qwen36-27b |" in text
    assert len(json.loads((root / campaign.EXCLUSIONS).read_text())) == 2


@pytest.mark.parametrize("profile, extra_tokens", [
    ("qwen3-embedding-0.6b", 5), ("embeddinggemma2-text-bf16", 0), ("embeddinggemma2-text-fp32", 0)])
def test_build_capacity_covers_prepared_benchmark_requests_and_extra_tokens(tmp_path, monkeypatch, profile,
                                                                             extra_tokens):
    from trtmc_aiperf_qual import absolute
    from trtmc_aiperf_qual.models import resolve_model

    environment = Environment({"repo": str(REPOSITORY), "bundle_root": str(tmp_path / "engines"),
                               "runtime_root": "/rt", "worker": "/rt/worker", "serve_python": "/py"})
    model = resolve_model(profile, environment)
    plans = {"stsb": [{"request": {"prompt": "short"}}],
             "scifact-retrieval": [{"request": {"prompt": "x" * 258}}]}  # over the catalog's 256 tokens
    monkeypatch.setattr(absolute, "plan", lambda environment, model, item: plans[item["suite"]])

    class Tokenizer:
        def __call__(self, text, *, add_special_tokens):
            assert add_special_tokens
            return {"input_ids": list(range(len(text)))}

    monkeypatch.setattr(absolute, "_candidate_tokenizer", lambda model: Tokenizer())
    command = bundles.build_command(environment, model, tmp_path / "build")
    descriptor = json.loads(Path(command[command.index("--model") + 1]).read_text())
    assert descriptor["max_sequence_length"] == model["candidate"]["max_sequence_length"] == 258 + extra_tokens
    assert model["candidate"]["bundle"].startswith(f"{profile}-benchmark/")
    assert plans["scifact-retrieval"][0]["request"]["prompt"] == "x" * 258
    evidence = json.loads((tmp_path / "build/benchmark-capacity.json").read_text())
    assert evidence["required_sequence_length"] == 258 + extra_tokens and evidence["extra_tokens"] == extra_tokens


def test_benchmark_capacity_planning_failure_prevents_a_catalog_fallback(tmp_path, monkeypatch):
    from trtmc_aiperf_qual import absolute
    from trtmc_aiperf_qual.models import resolve_model

    environment = Environment({"repo": str(REPOSITORY), "bundle_root": str(tmp_path / "engines"),
                               "runtime_root": "/rt", "worker": "/rt/worker", "serve_python": "/py"})
    model = resolve_model("qwen3-embedding-0.6b", environment)
    monkeypatch.setattr(absolute, "_candidate_tokenizer", lambda model: None)

    def unavailable(*args):
        raise ValueError("benchmark dataset unavailable")

    monkeypatch.setattr(absolute, "plan", unavailable)
    result = bundles.ensure_bundle(environment, model, tmp_path / "out")
    assert result["status"] == "failed" and "benchmark dataset unavailable" in result["reason"]
    assert not (tmp_path / "out/artifacts/build/candidate-model.json").exists()


def test_preflight_reports_missing_paths_and_interpreters(tmp_path):
    from trtmc_aiperf_qual import preflight

    (tmp_path / "repo/families").mkdir(parents=True)
    (tmp_path / "data").mkdir()
    worker = tmp_path / "rt/trtmc_benchmark_worker"
    worker.parent.mkdir()
    worker.write_text("#!/bin/sh\n")
    worker.chmod(0o755)
    environment = Environment({
        "repo": str(tmp_path / "repo"), "data_root": str(tmp_path / "data"), "bundle_root": str(tmp_path / "engines"),
        "runtime_root": str(tmp_path / "rt"), "worker": str(worker), "serve_python": str(tmp_path / "missing/python"),
        "aiperf": sys.executable,
        "hf_datasets_cache": str(tmp_path / "datasets"), "reference_env_root": str(tmp_path / "envs"),
        "ports": {"reference": 8900, "candidate": 8901}})
    checks = preflight.check_paths(environment)
    assert checks["repo"] == "ok" and checks["worker"] == "ok" and checks["bundle_root"] == "ok (created on first use)"
    assert checks["serve_python"].startswith("missing")
    assert preflight.problems(checks) == ["serve_python"]
    del environment.values["worker"]
    assert preflight.check_paths(environment)["worker"] == "missing key"


@pytest.mark.parametrize("convolution, expected", [
    ((0, "92300\n", ""), "ok (cuDNN 92300)"),
    ((1, "", "RuntimeError: cudnn_status: CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH"), "convolution failed"),
])
def test_doctor_runs_one_cudnn_convolution_in_the_serving_interpreter(tmp_path, monkeypatch, convolution, expected):
    from trtmc_aiperf_qual import preflight

    fingerprint = {"fingerprint": {"gpu_arch": "sm110", "packages": {"torch": "2.12.0"}}}

    def run(command, env, **_kwargs):
        if command[1:3] == ["-m", "trtmc_perf_serving"]:
            return subprocess.CompletedProcess(command, 0, json.dumps(fingerprint), "")
        if command[-1] == preflight.CONVOLUTION_PROBE:
            # The servers' interpreter and environment, serve_env included: the check is about those.
            assert command[0] == "serve-python" and env["LD_PRELOAD"] == "/opt/cudnn/libcudnn.so.9"
            return subprocess.CompletedProcess(command, *convolution)
        return subprocess.CompletedProcess(command, 0, "[]", "")  # every serving package imports

    monkeypatch.setattr(preflight.subprocess, "run", run)
    checks = preflight.check_serving(Environment({"repo": str(tmp_path), "serve_python": "serve-python",
                                                  "serve_env": {"LD_PRELOAD": "/opt/cudnn/libcudnn.so.9"}}))
    assert checks["cudnn"].startswith(expected) and convolution[2][-40:] in checks["cudnn"]
    assert preflight.problems(checks) == ([] if expected.startswith("ok") else ["cudnn"])


@pytest.mark.parametrize("probe, message", [
    ((0, json.dumps(["timm", "diffusers"]), ""), "['timm', 'diffusers']"),
    ((-9, "", ""), "the import probe failed (exit status -9)"),  # killed without a word: still no campaign
])
def test_run_all_does_not_start_without_the_serving_packages(tmp_path, monkeypatch, capsys, probe, message):
    """timm and diffusers serve the generic timm/ classifier and image-generation references: without them each
    such native reference would fail, hours into the campaign."""
    from trtmc_aiperf_qual import cli, preflight

    python = tmp_path / "python"
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)
    (tmp_path / "env.yaml").write_text(f"repo: {tmp_path}\nserve_python: {python}\n")
    probed = []

    def run(command, **_kwargs):
        probed.append(command[0])
        return subprocess.CompletedProcess(command, *probe)

    monkeypatch.setattr(preflight.subprocess, "run", run)
    monkeypatch.setattr("trtmc_aiperf_qual.campaign.run_all", lambda *args, **kwargs: pytest.fail("the campaign started"))
    assert cli.main(["run-all", "--environment", str(tmp_path / "env.yaml"), "--out-root", str(tmp_path / "out"),
                     "--profile", "x"]) == 2
    assert probed == [str(python)] and message in capsys.readouterr().err
    assert {"timm", "diffusers"} <= set(preflight.SERVE_PACKAGES)


def test_a_serving_package_that_fails_to_import_counts_as_missing(tmp_path, monkeypatch):
    """Installed is not enough: a package whose dependency is missing or mismatched fails on import."""
    from trtmc_aiperf_qual import preflight

    (tmp_path / "brokenpkg").mkdir()  # the repository root is on the serving PYTHONPATH
    (tmp_path / "brokenpkg/__init__.py").write_text("raise ImportError('torchvision is incompatible')\n")
    monkeypatch.setattr(preflight, "SERVE_PACKAGES", ("json", "brokenpkg", "absentpkg"))
    missing = preflight.missing_serve_packages(Environment({"repo": str(tmp_path), "serve_python": sys.executable}))
    assert missing == ["brokenpkg (ImportError: torchvision is incompatible)",
                       "absentpkg (ModuleNotFoundError: No module named 'absentpkg')"]


def test_summary_fetches_remote_result_roots_over_ssh(tmp_path):
    fake_ssh = tmp_path / "fake-ssh"
    fake_ssh.write_text('#!/usr/bin/env bash\n# fake-ssh HOST COMMAND: run COMMAND locally\nexec bash -c "$2"\n')
    fake_ssh.chmod(0o755)
    remote = tmp_path / "remote/results"
    (remote / "a").mkdir(parents=True)
    (remote / "a/report.json").write_text(json.dumps({"task": "classification", "verdict": {"category": "pass"}}))
    (remote / "a/model.json").write_text(json.dumps({"candidate": {"precision": "fp16"}}))
    (remote / "a/big.bin").write_bytes(b"x" * 1000)  # only result files are fetched
    roots = campaign.fetch_roots([f"gb300-1=nvidia@host:{remote}"], str(fake_ssh), tmp_path / "fetched")
    assert roots == [tmp_path / "fetched/gb300-1"] and not (roots[0] / "a/big.bin").exists()
    assert campaign.collect(roots)[0]["a"]["precision"]["trtmc"] == "fp16"  # the model's precision came along
    text, counts = campaign.summary(roots)
    assert counts == {"pass": 1} and "| Green | a | classification | — | gb300-1 |" in text
    local = tmp_path / "local-root"
    local.mkdir()
    assert campaign.fetch_roots([str(local)], str(fake_ssh), tmp_path / "fetched") == [local]


def test_summary_reports_an_unreachable_remote_root(tmp_path):
    fake_ssh = tmp_path / "fake-ssh"
    fake_ssh.write_text('#!/usr/bin/env bash\nexec bash -c "$2"\n')
    fake_ssh.chmod(0o755)
    with pytest.raises(ConfigError, match="cannot fetch"):
        campaign.fetch_roots([f"gb=host:{tmp_path / 'missing'}"], str(fake_ssh), tmp_path / "fetched")


def test_rejudge_can_take_todays_judging_settings(monkeypatch):
    from trtmc_aiperf_qual import cli, models

    recorded = {"catalog_profile": "bark-small", "absolute": [{"suite": "s", "gate": {"margin": 1.0}}],
                "supplementary": [{"check": "replay_parity"}],
                "performance": {"output_grader": "parity_audio", "reference_modes": ["eager"]}}
    today = {"absolute": [{"suite": "s", "gate": {"margin": 2.0}}], "accuracy_source": "absolute",
             "supplementary": [{"check": "replay_parity", "informational": True}],
             "performance": {"output_grader": "parity_audio", "output_grader_params": {"max_rms_ratio": 9.0},
                                    "reference_modes": ["eager", "compile"]}}
    monkeypatch.setattr(models, "resolve_model", lambda profile, environment: today)
    current = cli.current_settings(recorded, Environment({}))
    assert current["absolute"] == [{"suite": "s", "gate": {"margin": 2.0}}]
    assert current["supplementary"][0]["informational"]
    assert current["performance"]["output_grader_params"] == {"max_rms_ratio": 9.0}
    assert current["performance"]["reference_modes"] == ["eager"]  # what was measured stays


def test_summary_keeps_the_latest_result_of_a_profile_run_on_several_roots(tmp_path):
    for root, started, category in (("gb300-1", 200.0, "acc-issue"), ("gb300-2", 100.0, "pass")):
        (tmp_path / root / "m").mkdir(parents=True)
        (tmp_path / root / "m/report.json").write_text(json.dumps(
            {"task": "image_generation", "started": started, "verdict": {"category": category}}))
    for order in ([tmp_path / "gb300-1", tmp_path / "gb300-2"], [tmp_path / "gb300-2", tmp_path / "gb300-1"]):
        text, counts = campaign.summary(order)
        assert counts == {"acc-issue": 1} and "| Red | m | image_generation | — | gb300-1 |" in text


def test_summary_counts_every_planned_profile(tmp_path):
    root = tmp_path / "gb300-1"
    campaign.write_plan(root, ["a", "b"], [{"profile": "c", "reason": "no Task defaults for 'structured_decision' (c)"},
                                           {"profile": "bad", "reason": "unknown benchmark 'typo'"}])
    (root / "a").mkdir()
    (root / "a/report.json").write_text(json.dumps({"task": "t", "started": 1.0, "verdict": {"category": "pass"}}))
    text, counts = campaign.summary([root])
    assert counts == {"pass": 1, "not-run": 1, "config-error": 1}
    assert "| White | b | - | — | gb300-1 |" in text and "unknown benchmark 'typo'" in text
    assert "| White | c |" not in text and "no Task defaults" not in text
    assert len(json.loads((root / campaign.PLAN).read_text())["config_errors"]) == 2


def test_run_all_sets_aside_the_older_result_of_a_profile_that_no_longer_configures(tmp_path, monkeypatch):
    from trtmc_aiperf_qual import cli, models

    def broken(name, environment):
        raise ConfigError(f"unknown benchmark 'typo' ({name})")

    _named_as_given(monkeypatch)
    monkeypatch.setattr(cli, "load_environment", lambda path: Environment({}))
    monkeypatch.setattr(models, "resolve_model", broken)
    out = tmp_path / "gb300-1"
    (out / "m").mkdir(parents=True)
    (out / "m/report.json").write_text(json.dumps({"task": "t", "started": 1.0, "verdict": {"category": "pass"}}))

    assert cli.main(["run-all", "--profile", "m", "--environment", str(tmp_path / "env.yaml"),
                     "--out-root", str(out)]) == 2
    text, counts = campaign.summary([out])
    assert counts == {"config-error": 1} and "unknown benchmark 'typo'" in text
    assert [path.name for path in out.iterdir() if campaign.KEPT_ASIDE.search(path.name)] != []


def test_run_all_exit_code_reports_harness_failures():
    assert campaign.exit_code([{"category": "pass"}, {"category": "acc-issue"}], []) == 0
    assert campaign.exit_code([{"category": "error"}], []) == 1
    assert campaign.exit_code([{"category": "build-failed"}], []) == 1
    assert campaign.exit_code([], [{"profile": "c", "reason": "x"}]) == 2


def test_summary_notes_trtmc_regressions_against_a_baseline(tmp_path):
    for root, p50 in (("now", 11.0), ("before", 10.0)):
        (tmp_path / root / "m").mkdir(parents=True)
        (tmp_path / root / "m/report.json").write_text(json.dumps({
            "task": "t", "started": 1.0, "verdict": {"category": "pass"},
            "performance": [{"reference_mode": "eager", "light": "green", "candidate": {"p50_ms": p50}}]}))
    text, _ = campaign.summary([tmp_path / "now"], [tmp_path / "before"])
    assert "regression: TRTMC eager p50 +10.0% vs baseline" in text


def test_summary_names_the_native_mode_and_keeps_regressions_across_a_mode_change(tmp_path):
    for root, p50, mode in (("now", 11.0, "compile"), ("before", 10.0, "eager")):
        (tmp_path / root / "m").mkdir(parents=True)
        (tmp_path / root / "m/report.json").write_text(json.dumps({
            "task": "t", "started": 1.0, "verdict": {"category": "measured"}, "performance_source": "quality",
            "performance": [{"reference_mode": mode, "request": "mmlu", "kind": "natural_dataset", "pairs": 2,
                             "matched_pairs": 2, "complete": True, "light": "informational",
                             "candidate": {"p50_ms": p50}, "reference": {"p50_ms": 30.0}}]}))
    text, _ = campaign.summary([tmp_path / "now"], [tmp_path / "before"])
    assert "mmlu: TRTMC 11.0 ms · native compile 30.0 ms" in text
    assert "regression: TRTMC mmlu p50 +10.0% vs baseline" in text  # the native mode is not part of the key


def test_regression_notes_skip_entries_without_a_trtmc_timing():
    rows = {"m": {"perf": [{"reference_mode": "eager", "request": "catalog", "candidate": {"p50_ms": 11.0}}]}}
    baseline = {"m": {"perf": [{"reference_mode": "eager", "request": "catalog", "candidate": {"p50_ms": 10.0}},
                               {"reference_mode": "compile", "request": "catalog", "light": "n/a", "candidate": {}}]}}
    campaign.annotate_regressions(rows, baseline)
    assert rows["m"]["baseline"] == {"catalog": pytest.approx(10.0)}
    assert rows["m"]["notes"].startswith("regression: TRTMC catalog p50 +10.0% vs baseline")


def test_the_qualifying_fixed_light_is_the_one_reported():
    row = {"perf": [{"reference_mode": "eager", "configured_mode": "compile", "qualifying": True, "request": "catalog"},
                    {"reference_mode": "compile", "qualifying": False, "request": "catalog"},
                    {"reference_mode": "eager", "request": "old"}]}  # a report without the flag: eager qualifies
    assert [item["request"] for item in campaign.reported_perf(row)] == ["catalog", "old"]


def test_html_report_lists_failures_first_with_evidence(tmp_path):
    from trtmc_aiperf_qual.report_html import render

    root = tmp_path / "gb300-1"
    for name, category in (("good", "pass"), ("bad", "acc-issue")):
        (root / name).mkdir(parents=True)
        (root / name / "report.md").write_text("x")
        (root / name / "report.json").write_text(json.dumps({
            "task": "t", "started": 1.0, "verdict": {"category": category}, "repro": f"trtmc-aiperf-qual run --profile {name}",
            "accuracy": [{"suite": "s", "status": "fail" if name == "bad" else "pass", "passed": 1, "samples": 2,
                          "required_passes": 2, "failures": [{"conversation_id": "session_000001",
                                                              "explanation": "answer differs", "actual": "B",
                                                              "expected": "C"}]}]}))
    rows, counts, rank = campaign.collect([root])
    page = render(rows, counts, rank, tmp_path / "report.html", context=campaign.run_context([root]),
                  links=[("Reruns", "reruns/report.html")], reruns={"bad": "green"}).read_text()
    assert '<a href="reruns/report.html">Reruns</a>' in page and "<th>Rerun</th>" in page
    assert page.index(">bad<") < page.index(">good<") and "answer differs" in page
    assert 'href="gb300-1/bad/report.md"' in page and "trtmc-aiperf-qual run --profile bad" in page
    bad = page[page.index(">bad<"):page.index(">good<")]
    assert "<span class='signal signal-green'><span class='light'></span>Green</span>" in bad  # the rerun's result
    assert "data-result='red' data-k='bad" in page and "<span>s</span><strong>1/2</strong>" in bad  # values only
    assert "<div class='detail'>Acc outside tolerance</div>" in page  # a short label; the reason is in the evidence
    assert "gb300-1: host -" in page and "Models <strong>2</strong>" in page
    assert "<span class='signal signal-yellow' title='Yellow'><span class='light'></span></span><strong>1</strong>" in page
    assert "Pass rate <strong>50.0%</strong>" in page  # Green + Yellow of every model
    legend = page[page.index("<dl class='legend'>"):page.index("</dl>")]
    assert legend.count("<div><dt>") == 4  # one line per result



def test_hosts_that_may_merge_show_the_same_campaign_inputs(tmp_path):
    required = {"harness": "h", "code": {"core": "c"}, "versions": {"harness": {"tensorrt": "11.4.0.106"}}}
    roots = []
    for host, runtime, harness in (("host-a", "r1", "h"), ("host-b", "r2", "h"), ("host-c", "r1", "other")):
        root = tmp_path / host
        root.mkdir()
        inputs = {**required, "harness": harness, "informational": {"runtime": runtime, "dependencies": {"harness": host}}}
        (root / campaign.PLAN).write_text(json.dumps({"host": host, "fragment": "q001-1", "inputs": inputs}))
        roots.append(root)

    digests = [part.split("campaign inputs ")[1] for part in campaign.run_context(roots).split(" · ")]

    assert digests[0] == digests[1]  # only each host's own runtime build and dependency set differ
    assert digests[2] != digests[0]


def test_run_context_aggregates_repeated_queue_fragments_per_host(tmp_path):
    """Dynamic-queue campaigns produce hundreds of fragments; run_context collapses them per (host, inputs)."""
    required = {"code": "c", "harness": "h", "tensorrt": "11.4", "torch": "2.9", "transformers": "5.0"}
    roots = []
    for frag, host, started in (
        ("q001-1", "host-a", 1000.0),
        ("q002-1", "host-b", 1100.0),
        ("q003-1", "host-a", 2000.0),
        ("q004-1", "host-b", 2500.0),
    ):
        root = tmp_path / frag
        (root / f"m-{frag}").mkdir(parents=True)
        (root / campaign.PLAN).write_text(json.dumps({"host": host, "fragment": frag, "inputs": required}))
        (root / f"m-{frag}" / "report.json").write_text(json.dumps({
            "task": "t", "started": started, "verdict": {"category": "measured"},
        }))
        roots.append(root)

    context = campaign.run_context(roots)
    entries = context.split(" · ")
    assert len(entries) == 2
    assert "host host-a (2 fragments)" in entries[0]
    assert "host host-b (2 fragments)" in entries[1]
    assert "q001-1" not in context and "q003-1" not in context


def test_html_pass_rate_excludes_inconclusive_accuracy(tmp_path):
    from trtmc_aiperf_qual.report_html import render

    categories = {"g": "pass", "y": "acc-inconclusive", "r": "acc-issue", "w": "error"}
    rows = {name: {"category": category, "task": "t", "accuracy": [], "perf": [], "root": "h"}
            for name, category in categories.items()}
    page = render(rows, {}, {}, tmp_path / "report.html").read_text()
    green, yellow = (f"<span class='signal signal-{result}' title='{result.title()}'><span class='light'></span></span>"
                     for result in ("green", "yellow"))
    assert f"Pass {green}<span class='none'>+</span>{yellow}<strong>1</strong>" in page  # lights, not words
    assert "Pass rate <strong>25.0%</strong>" in page and "Valid comparisons <strong>3 / 4</strong>" in page
    assert "Pass rate <strong>—</strong>" in render({}, {}, {}, tmp_path / "empty.html").read_text()


def test_html_labels_say_in_a_few_words_why_a_result_is_not_green():
    from trtmc_aiperf_qual.report_html import _issue

    def timed(reason):
        return {"category": "perf-inconclusive", "accuracy": [], "perf": [{"light": "white", "reasons": [reason]}]}

    assert _issue("m", timed("TRTMC CI ±5.54% > 5.0%"), "white") == "Perf TRTMC CI ±5.54%"
    assert _issue("m", timed("reference timed at bf16, TRTMC runs fp16"), "white") == "Perf precision differs"
    assert _issue("m", timed("work differs: TRTMC [...] vs native [...]"), "white") == "Perf outputs differ"
    assert _issue("m", timed("TRTMC: 1 responses report no work"), "white") == "Perf work not reported"
    assert _issue("m", timed("native: no work evidence"), "white") == "Perf work not reported"
    scored = {"category": "acc-issue", "perf": [], "accuracy": [{"status": "fail", "metrics": {"trtmc_score": 1.0}}]}
    assert _issue("m", scored, "red") == "Acc below native"
    parity = {"category": "acc-issue", "perf": [], "accuracy": [{"status": "fail", "passed": 398, "samples": 400}]}
    assert _issue("m", parity, "red") == "Acc outside tolerance"
    unfit = {"category": "error", "perf": [], "accuracy": [
        {"status": "error", "error": "no lambada problem fits the bundle's 32-token sequence length"}]}
    assert _issue("m", unfit, "white") == "no problem fits the bundle"
    gated = {"category": "build-failed", "accuracy": [], "perf": [], "notes": "checkpoint: 403 Client Error"}
    assert _issue("m", gated, "white") == "HTTP 403"
    assert _issue("m", {"category": "not-covered", "accuracy": [], "perf": []}, "white") == "not covered"


def test_aggregate_results_report_metrics_not_a_zero_pass_count():
    from trtmc_aiperf_qual.report import counted

    assert counted({"passed": None, "samples": 0, "metrics": {"min_psnr": 10.1}}) == "min_psnr 10.1"
    assert counted({"passed": 3, "samples": 4}) == "3/4"


def test_serving_sweep_fits_the_bundle_and_compares_throughput():
    from trtmc_aiperf_qual import sweep

    assert sweep.lengths({"isl": 96, "osl": 32}, 129) == (81, 32) and sweep.lengths({}, None) == (96, 32)
    fast = [{"concurrency": 4, "request_throughput_avg": 20.0}]
    slow = [{"concurrency": 4, "request_throughput_avg": 10.0}]
    compared = sweep.compare(fast, slow, 5)
    assert compared["light"] == "green" and compared["throughput_ratio"] == 2.0
    assert sweep.compare(slow, fast, 5)["light"] == "red"
    assert sweep.compare([{**fast[0], "request_error_rate_avg": 3.0}], slow, 5)["light"] == "white"


def test_a_timed_request_must_state_its_generation_controls():
    from trtmc_aiperf_qual.suites import unstated_defaults

    assert unstated_defaults({"prompt": "cat", "num_steps": -1, "guidance_scale": -1.0, "num_frames": 17}) == \
        ["num_steps", "guidance_scale"]
    assert unstated_defaults({"prompt": "cat", "num_steps": 4}) == []


def test_latent_seeds_give_each_sample_its_own_replayed_noise():
    from trtmc_aiperf_qual.suites import Suite, request_sha, with_latent_seeds

    samples = [{"sample_id": str(i), "request": {"prompt": f"p{i}"}, "request_sha": "old"} for i in range(3)]
    seeded = with_latent_seeds(Suite("s", "key", samples, {"key": "key"}))
    assert [sample["request"]["latent_seed"] for sample in seeded.samples] == [1000, 1001, 1002]
    assert seeded.samples[1]["request_sha"] == request_sha({"prompt": "p1", "latent_seed": 1001})
    assert seeded.key != "key" and seeded.manifest["latent_seed_base"] == 1000 and "latent_seed" not in samples[0]["request"]


def test_replay_parity_compares_both_sides_with_the_full_precision_render(tmp_path):
    from trtmc_aiperf_qual import replay_parity

    def row(candidate_ref, native_ref, candidate=(20.0, 0.8)):
        return {"candidate": {"psnr": candidate[0], "ssim": candidate[1]},
                "candidate_ref": candidate_ref and {"psnr": candidate_ref[0], "ssim": candidate_ref[1]},
                "native_ref": native_ref and {"psnr": native_ref[0], "ssim": native_ref[1]}}

    samples = [{"sample_id": str(i), "request": {}} for i in range(5)]
    check = {"max_psnr_gap_db": 3.0, "max_ssim_gap": 0.05}
    same = [row((25.7, 0.91), (25.8, 0.91)), row((25.5, 0.90), (25.0, 0.90)), row((26.0, 0.92), (26.5, 0.92)),
            row(None, None), row(None, None)]
    verdict = replay_parity.judge(same, samples, check, planned=3)  # beyond the budget: informational only
    assert verdict["status"] == "pass" and verdict["samples"] == 3 and verdict["metrics"]["yardstick"] == "full precision"
    assert abs(verdict["metrics"]["psnr_gap_db"] - 0.1 / 3) < 1e-9  # gaps 0.1, -0.5, 0.5
    partial = replay_parity.judge(same, samples, check, planned=5)  # two planned renders missing: no silent removal
    assert partial["metrics"]["yardstick"] == "fallback" and partial["samples"] == 5
    assert partial["metrics"]["fallback_reason"] == "3 of 5 full-precision renders usable"
    lost = [dict(r, frames=[1, 0]) if i == 1 else r for i, r in enumerate(same[:3])]
    assert replay_parity.judge(lost, samples[:3], check)["status"] == "error"  # a native output missing
    gone = [dict(same[0], candidate=None, frames=[0, 1])] + same[1:3]
    failed_candidate = replay_parity.judge(gone, samples[:3], check)
    assert failed_candidate["status"] == "fail" and failed_candidate["failures"][0]["explanation"] == "no TRTMC output"
    worse = [row((13.9, 0.55), (24.7, 0.89)), row((14.5, 0.58), (25.0, 0.90)), row((13.0, 0.50), (24.0, 0.88))]
    failed = replay_parity.judge(worse, samples[:3], check)
    assert failed["status"] == "fail" and failed["passed"] == 0 and "vs full precision" in failed["failures"][0]["explanation"]
    noisy = [row((20.0, 0.9), (30.0, 0.9)), row((30.0, 0.9), (22.0, 0.9)), row((24.0, 0.9), (25.0, 0.9))]
    assert replay_parity.judge(noisy, samples[:3], check)["status"] == "pass"  # gap 1 dB on average
    overflow = [row((20.0, 0.8), (5.4, 0.0)), row((20.0, 0.8), (12.6, 0.04)), row((20.0, 0.8), (24.0, 0.9))]
    fallback = replay_parity.judge(overflow, samples[:3], check)  # most full-precision renders broke
    assert fallback["metrics"]["yardstick"] == "fallback" and fallback["status"] == "pass"
    assert fallback["gate"] == {"min_psnr_db": 19.0, "min_ssim": 0.8, "min_pass_rate": 0.9}
    record = {"observation": {"latent_replay": True}}
    assert replay_parity.not_replayed({"candidate": [(tmp_path, record)], "native": [(tmp_path, {"observation": {}})]}) == ["native"]


def test_sampled_frames_and_broken_floors(tmp_path):
    from trtmc_aiperf_qual import replay_parity
    from trtmc_aiperf_qual.generation import is_video, media_source

    record = {"observation": {"frame_artifacts": ["/x/000000.png", "/x/000062.png"], "artifact_indices": [0, 62]}}
    assert media_source(tmp_path, record) == {"dir": str(tmp_path), "files": ["/x/000000.png", "/x/000062.png"],
                                              "indices": [0, 62]}
    assert media_source(tmp_path, {"observation": {}}) == {"dir": str(tmp_path)}
    assert is_video({"media_type": "video"}) and is_video({"num_frames": 17}) and not is_video({"num_frames": 1})
    assert replay_parity.drop([2.0], 1.0) == (2.0, None, True)  # a single pair is judged by the limit alone
    samples = [{"sample_id": "0", "request": {"prompt": "p"}}]
    rows = [{"candidate": {"psnr": 18.0, "ssim": 0.75}, "candidate_ref": {"psnr": 9.0, "ssim": 0.1},
             "native_ref": {"psnr": 8.0, "ssim": 0.1}}]
    broken = replay_parity.judge(rows, samples, {})  # an 8 dB full-precision render broke: 19 dB / 0.8 instead
    assert broken["metrics"]["yardstick"] == "fallback" and broken["status"] == "fail"


def test_recheck_replaces_only_the_rechecked_entries(tmp_path, monkeypatch):
    import json

    from trtmc_aiperf_qual import cli, models, runner, services

    out = tmp_path / "m"
    out.mkdir()
    (out / "model.json").write_text(json.dumps({"catalog_profile": "m", "supplementary": []}))
    (out / "report.json").write_text(json.dumps({"accuracy": [
        {"suite": "family-case", "status": "pass"}, {"suite": "geneval", "status": "fail"},
        {"suite": "replay-parity", "status": "fail"}]}))
    check = {"check": "geneval", "suite": "geneval-200"}
    monkeypatch.setattr(models, "resolve_model", lambda profile, environment: {"supplementary": [check],
                                                                                "reference": {"backend": "reference"}})
    monkeypatch.setattr(services, "reference_python", lambda environment, model: "/ref/python")
    monkeypatch.setattr(runner, "supplementary", lambda environment, model, check, python, out: [
        {"suite": "geneval", "status": "pass"}])
    judged = []
    monkeypatch.setattr(cli, "rejudge_reports", lambda outs, environment: judged.append(outs) or 0)
    assert cli.recheck_reports([out], environment=Environment({})) == 0 and judged == [[out]]
    suites = {item["suite"]: item["status"] for item in json.loads((out / "report.json").read_text())["accuracy"]}
    assert suites == {"family-case": "pass", "geneval": "pass", "replay-parity": "fail"}
    assert json.loads((out / "model.json").read_text())["supplementary"] == [check]


def test_recheck_after_cleanup_requires_a_bundle_without_replacing_valid_scores(tmp_path, monkeypatch):
    from trtmc_aiperf_qual import cli, models

    out = tmp_path / "m"
    out.mkdir()
    report = '{"accuracy": [{"suite": "geneval", "status": "pass"}]}'
    (out / "report.json").write_text(report)
    (out / "model.json").write_text(json.dumps({"catalog_profile": "m", "supplementary": [],
                                               "candidate": {"bundle": "m/m.bundle"}}))
    (out / "retention.json").write_text(json.dumps({"temporary_files": {"media_recheck": "regenerate"}}))
    monkeypatch.setattr(models, "resolve_model", lambda *args: {
        "supplementary": [{"check": "geneval"}], "reference": {"backend": "reference"}})
    with pytest.raises(ConfigError, match="bundle is missing"):
        cli.recheck_reports([out], Environment({"bundle_root": str(tmp_path / "bundles")}))
    assert (out / "report.json").read_text() == report


@pytest.mark.parametrize("missing", ["bundle", "environment"])
def test_batch_recheck_checks_all_prerequisites_before_changing_any_report(tmp_path, monkeypatch, missing):
    from trtmc_aiperf_qual import cli, models, runner, services

    outs = [tmp_path / name for name in ("a", "b")]
    report = '{"accuracy": [{"suite": "geneval", "status": "pass"}]}'
    for out in outs:
        out.mkdir()
        (out / "report.json").write_text(report)
        (out / "model.json").write_text(json.dumps({"catalog_profile": out.name, "supplementary": [],
            "candidate": {"bundle": f"{out.name}/{out.name}.bundle"}}))
        (out / "retention.json").write_text(json.dumps({"temporary_files": {"media_recheck": "regenerate"}}))
    bundle = tmp_path / "bundles/a/a.bundle"
    bundle.parent.mkdir(parents=True)
    bundle.write_bytes(b"available")
    if missing == "environment":
        other = tmp_path / "bundles/b/b.bundle"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"available")
    monkeypatch.setattr(models, "resolve_model", lambda *args: {
        "supplementary": [{"check": "geneval"}], "reference": {"backend": "reference"}})
    def native_python(environment, model):
        if missing == "environment" and model["catalog_profile"] == "b":
            raise ConfigError("reference environment unavailable")
        return "/ref/python"
    monkeypatch.setattr(services, "reference_python", native_python)
    ran = []
    monkeypatch.setattr(runner, "supplementary", lambda *args: ran.append(args[-1]) or [
        {"suite": "geneval", "status": "fail"}])
    with pytest.raises(ConfigError, match="missing|unavailable"):
        cli.recheck_reports(outs, Environment({"bundle_root": str(tmp_path / "bundles")}))
    assert not ran
    assert all((out / "report.json").read_text() == report for out in outs)


def test_recheck_reuses_a_generation_only_for_the_same_requests(tmp_path):
    import json

    from trtmc_aiperf_qual import generation
    from trtmc_aiperf_qual.suites import Suite

    suite = Suite("s", "k", [{"sample_id": "0", "request": {"prompt": "a", "latent_seed": 1000}}], {})
    out = tmp_path / "replay-candidate"
    (out / "scratch" / "r1").mkdir(parents=True)
    (out / "aiperf.inputs.jsonl").write_text(json.dumps({"text": json.dumps({"request": suite.samples[0]["request"]})}) + "\n")
    (out / "records.jsonl").write_text(json.dumps({"route": "/v1/tasks/generate_image", "request_id": "r1"}) + "\n")
    (out / "aiperf").mkdir()
    (out / "aiperf/inputs.json").write_text(json.dumps({"data": [{"session_id": "session_000000"}]}))
    (out / "aiperf/profile_export_raw.jsonl").write_text(json.dumps({
        "metadata": {"benchmark_phase": "profiling", "x_request_id": "r1",
                     "conversation_id": "session_000000"}, "status": 200,
        "payload": {"request": suite.samples[0]["request"]}}) + "\n")
    assert generation._earlier(out, suite) == [(out / "scratch" / "r1", {"route": "/v1/tasks/generate_image",
                                                                            "request_id": "r1"})]
    other = Suite("s", "k", [{"sample_id": "0", "request": {"prompt": "b"}}], {})
    assert generation._earlier(out, other) is None


@pytest.fixture
def media_recheck(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from trtmc_aiperf_qual import aiperf_metrics, aiperf_runner, cli, execution, generation, models, runner, services
    from trtmc_aiperf_qual.suites import single_request_suite

    out = tmp_path / "result"
    out.mkdir()
    check = {"check": "geneval", "suite": "geneval"}
    model = {**_model("m", "org/m", "image_generation"), "operation": "generate_image", "absolute": [],
             "supplementary": [check], "accuracy_source": "task", "reference": {"backend": "reference"},
             "performance": {"measurement": {"warmup": 1}}}
    environment = Environment({"aiperf": "aiperf", "hf_datasets_cache": str(tmp_path),
                               "bundle_root": str(tmp_path / "bundles")})
    bundle = bundles.bundle_path(environment, model)
    bundle.parent.mkdir(parents=True)
    bundle.write_bytes(b"bundle")
    suite = single_request_suite("geneval", {"prompt": "cat", "height": 8, "width": 8,
                                             "num_steps": 2, "guidance_scale": 1.0}, {})
    state = {"side": None, "calls": [], "times": {"candidate": 40, "reference": 20},
             "passed": {"candidate": False, "reference": True}, "model": model, "suite": suite}

    @contextmanager
    def serving(environment, model, backend, directory, **kwargs):
        directory.mkdir(parents=True, exist_ok=True)
        state["side"] = "candidate" if backend == "trtmc" else "reference"
        if state.get("startup_failure") == state["side"]:
            raise RuntimeError("backend startup failed")
        with execution.service({"side": state["side"], "operation": "generate_image", "mode": "eager",
                                "precision": "fp16", "replicas": 1, "timing_scope": "task-call-wall"}):
            yield {"url": "http://unused"}

    def send(command, log, env, timeout):
        directory = Path(command[command.index("--artifact-dir") + 1])
        side = state["side"]
        if state.get("client_failure") == side:
            raise RuntimeError("client failed before exporting responses")
        state["calls"].append(side)
        request_id = f"r{len(state['calls'])}"
        work = directory.parent / "scratch" / request_id
        work.mkdir(parents=True)
        ms = state["times"][side]
        observation = {"passed": state["passed"][side], "media_digest": {"frames": 1, "height": 8, "width": 8}}
        record = {"request_id": request_id, "route": "/v1/tasks/generate_image", "observation": observation}
        (directory.parent / "records.jsonl").write_text(json.dumps(record) + "\n")
        raw = {"metadata": {"benchmark_phase": "profiling", "conversation_id": "session_000000",
                            "x_request_id": request_id}, "status": 200, "payload": {"request": suite.samples[0]["request"]},
               "responses": [{"text": json.dumps({"id": request_id, "trtmc_timing": {"model_call_ms": ms},
                                                   "trtmc_observation": observation})}]}
        (directory / "inputs.json").write_text(json.dumps({"data": [{"session_id": "session_000000"}]}))
        (directory / aiperf_runner.RAW_EXPORT).write_text(json.dumps(raw) + "\n")
        (directory / "profile_export_aiperf.json").write_text(json.dumps({"request_latency": {"p50": ms}}))
        return 0

    def score(environment, model, check, python, work):
        native = generation.generate(environment, model, "reference", work / "geneval-native", suite,
                                     reuse=check.get("reuse_outputs", False))
        candidate = generation.generate(environment, model, "trtmc", work / "geneval-candidate", suite,
                                        reuse=check.get("reuse_outputs", False))
        if state.get("score_failure"):
            raise ValueError("scorer failed")
        passed = native[0][1]["observation"]["passed"] and candidate[0][1]["observation"]["passed"]
        return [{"suite": "geneval", "source": "task", "status": "pass" if passed else "fail"}]

    monkeypatch.setattr(generation, "serving", serving)
    monkeypatch.setattr(aiperf_runner, "_run", send)
    monkeypatch.setattr(aiperf_runner, "_wait_ready", lambda out: None)
    monkeypatch.setattr(runner, "gpu_busy_percent", lambda: 0)
    monkeypatch.setattr(runner, "supplementary", score)
    monkeypatch.setattr(models, "resolve_model", lambda *args: model)
    monkeypatch.setattr(services, "reference_python", lambda *args: "/unused/python")
    evidence = execution.Session(out, {"warmup": 1}, lambda: 0, lambda observation: (), lambda a, b: True)
    with execution.session(evidence):
        accuracy = score(environment, model, {**check, "reuse_outputs": False}, "/unused/python", out / "artifacts")
        other = single_request_suite("untouched", suite.samples[0]["request"], {})
        state["times"] = {"candidate": 7, "reference": 9}
        for backend in ("reference", "trtmc"):
            generation.generate(environment, model, backend, out / "artifacts" / f"untouched-{backend}", other)
    report = {"model": "m", "operation": "generate_image", "provenance": {}, "performance_source": "quality",
              "accuracy": accuracy, "performance": evidence.natural_performance(accuracy),
              "aiperf_metrics": aiperf_metrics.entries(evidence.batches),
              "execution": {"records": "execution.jsonl"}}
    (out / "report.json").write_text(json.dumps(report))
    (out / "model.json").write_text(json.dumps(model))
    return out, environment, state, cli


@pytest.mark.parametrize("mode, calls, native_ms", [("cleanup", 2, 100), ("regenerate", 2, 100), ("candidate", 1, 20)])
def test_recheck_keeps_accuracy_timings_and_raw_evidence_aligned(media_recheck, mode, calls, native_ms):
    import shutil

    from trtmc_aiperf_qual import benchmark_perf

    out, environment, state, cli = media_recheck
    originals = {p: p.read_bytes() for p in out.rglob("profile_export_raw.jsonl")}
    execution_before = (out / "execution.jsonl").read_bytes()
    if mode == "cleanup":
        cleanup = retention.cleanup_temporary(Environment({"retention": {"temporary_files": "delete_unless_error"}}),
                                               out, "pass")
        (out / "retention.json").write_text(json.dumps({"temporary_files": cleanup}))
    elif mode == "candidate":
        shutil.rmtree(out / "artifacts/geneval-candidate/scratch")
    state["times"] = {"candidate": 50, "reference": 100}
    state["passed"]["candidate"] = True
    before = len(state["calls"])
    assert cli.recheck_reports([out], environment, regenerate=mode == "regenerate") == 0
    updated = json.loads((out / "report.json").read_text())
    measured = next(item for item in updated["performance"] if item["request"] == "geneval")
    assert measured["candidate"]["p50_ms"] == 50 and measured["reference"]["p50_ms"] == native_ms
    assert len(state["calls"]) - before == calls
    assert updated["accuracy"][0]["status"] == "pass" and updated["verdict"]["perf"] == "measured"
    assert next(item for item in updated["performance"] if item["request"] == "untouched")["candidate"]["p50_ms"] == 7
    assert (out / "execution.jsonl").read_bytes() == execution_before
    assert all(p.read_bytes() == contents for p, contents in originals.items())
    clients = {item["side"]: item["metrics"]["request_latency"]["p50"] for item in updated["aiperf_metrics"]
               if item["workload"] == "geneval"}
    assert clients == {"candidate": 50, "reference": native_ms}
    assert benchmark_perf.refresh(out, updated)["performance"] == updated["performance"]
    before = len(state["calls"])
    assert cli.recheck_reports([out], environment) == 0
    assert len(state["calls"]) == before  # rescore the latest saved outputs, without inference


@pytest.mark.parametrize("failure", ["startup_failure", "client_failure", "score_failure"])
def test_recheck_failures_keep_original_evidence_and_only_report_actual_timings(media_recheck, failure):
    from trtmc_aiperf_qual import benchmark_perf

    out, environment, state, cli = media_recheck
    original = {p: p.read_bytes() for p in out.rglob("profile_export_raw.jsonl")}
    state["times"] = {"candidate": 50, "reference": 100}
    state[failure] = True if failure == "score_failure" else "candidate"
    cli.recheck_reports([out], environment, regenerate=True)
    result = json.loads((out / "report.json").read_text())
    measured = next(item for item in result["performance"] if item["request"] == "geneval")
    assert result["verdict"]["acc"] == "error"
    assert measured["reference"]["p50_ms"] == 100
    assert measured["candidate"]["p50_ms"] == (50 if failure == "score_failure" else None)
    assert result["verdict"]["perf"] == ("measured" if failure == "score_failure" else "error")
    assert all(p.read_bytes() == contents for p, contents in original.items())
    assert benchmark_perf.refresh(out, result)["performance"] == result["performance"]


def test_rechecked_measurements_survive_moving_the_model_result(media_recheck):
    from trtmc_aiperf_qual import benchmark_perf
    from trtmc_aiperf_qual.artifacts import resolve_path

    out, environment, state, cli = media_recheck
    cli.recheck_reports([out], environment, regenerate=True)
    moved = out.with_name("moved")
    out.rename(moved)
    result = json.loads((moved / "report.json").read_text())
    execution = moved / result["execution"]["records"]
    for batch in map(json.loads, execution.read_text().splitlines()):
        for row in batch["records"]:
            assert resolve_path(moved, row["output_ref"]["aiperf_run"]).is_dir()
    assert benchmark_perf.refresh(moved, result)["performance"] == result["performance"]


def test_informational_recheck_keeps_the_selected_benchmark_measurements(media_recheck, monkeypatch):
    from trtmc_aiperf_qual import generation, runner
    from trtmc_aiperf_qual.suites import single_request_suite

    out, environment, state, cli = media_recheck
    state["model"]["supplementary"].append({"check": "replay_parity", "informational": True})
    diagnostic = single_request_suite("diagnostic", state["suite"].samples[0]["request"], {})

    def score(environment, model, check, python, work):
        for backend in ("reference", "trtmc"):
            generation.generate(environment, model, backend, work / f"diagnostic-{backend}", diagnostic,
                                reuse=check["reuse_outputs"])
        return [{"suite": "replay-parity", "source": "task", "status": "fail"}]

    monkeypatch.setattr(runner, "supplementary", score)
    state["times"] = {"candidate": 50, "reference": 100}
    for _ in range(2):
        cli.recheck_reports([out], environment, only=["replay_parity"], regenerate=True)
        result = json.loads((out / "report.json").read_text())
        selected = next(item for item in result["performance"] if item["request"] == "geneval")
        assert selected["candidate"]["p50_ms"] == 40 and selected["reference"]["p50_ms"] == 20
        assert result["verdict"]["perf"] == "measured"
        assert not any(item["request"] == "diagnostic" for item in result["performance"])
        assert next(item for item in result["accuracy"] if item["suite"] == "replay-parity")["informational"]
        assert len([item for item in result["aiperf_metrics"] if item["workload"] == "diagnostic"]) == 2


def test_replay_parity_runs_only_for_families_that_take_caller_latents(tmp_path):
    from trtmc_aiperf_qual import replay_parity, runner

    assert replay_parity.run(None, {"family": "sana_wm"}, {"latent_replay_families": ["qwen_image"]}, "py",
                             tmp_path) == []
    assert runner.SUPPLEMENTARY_SUITES["replay_parity"] == ("replay-parity",)
    assert runner.SUPPLEMENTARY_CHECKS["replay_parity"] is replay_parity.run


def test_edit_inputs_are_center_cropped_to_cached_squares(tmp_path):
    import pytest

    Image = pytest.importorskip("PIL.Image")
    from trtmc_aiperf_qual.suites import _square_crop

    source = tmp_path / "wide.png"
    pixels = Image.new("RGB", (426, 320), (0, 0, 255))
    pixels.paste((255, 0, 0), (53, 0, 373, 320))  # the centered 320x320 square is red
    pixels.save(source)
    square = _square_crop(source, tmp_path / "cache")
    with Image.open(square) as image:
        assert image.size == (320, 320) and image.getpixel((0, 0)) == (255, 0, 0)
    assert _square_crop(source, tmp_path / "cache") == square and square.parent == tmp_path / "cache" / "trtmc-derived"


def test_gpu_busy_ignores_the_tail_of_our_own_request(monkeypatch):
    from types import SimpleNamespace

    from trtmc_aiperf_qual import runner

    def readings(values):
        sequence = iter(values)
        return lambda *args, **kwargs: SimpleNamespace(stdout=f"{next(sequence)}\n")

    monkeypatch.setattr(runner.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(subprocess, "run", readings([71, 40, 0, 0, 0]))
    assert runner.gpu_busy_percent(samples=5) == 0  # our own request decayed
    monkeypatch.setattr(subprocess, "run", readings([62, 66, 60, 64, 61]))
    assert runner.gpu_busy_percent(samples=5) == 60  # another process keeps the GPU busy


def test_gpu_probe_selects_the_benchmark_device(monkeypatch):
    from types import SimpleNamespace

    from trtmc_aiperf_qual import runner

    calls = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-selected")
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: calls.append(args) or SimpleNamespace(stdout="0\n"))
    assert runner.gpu_busy_percent() == 0
    assert calls[0][1:3] == ["-i", "GPU-selected"]


def test_media_sweep_steps_decomposition_and_light(tmp_path):
    from trtmc_aiperf_qual import sweep
    from trtmc_aiperf_qual.report import write_report

    assert sweep.media_variants({"num_steps": 30}) == [15, 30] and sweep.media_variants({"num_steps": 1}) == [None]
    assert sweep.media_variants({"num_steps": 4}) == [2, 4] and sweep.media_variants({}) == [None]
    stats = sweep.media_stats([{"timing": {"model_call_ms": 300.0, "peak_memory_mb": 900.0}},
                               {"timing": {"model_call_ms": 100.0, "peak_memory_mb": 1000.0}},
                               {"timing": {"model_call_ms": 200.0}}])
    assert stats == {"measured": 3, "model_call_p50_ms": 200.0, "peak_memory_mb": 1000.0}
    candidate = [{"steps": 2, "model_call_p50_ms": 300.0}, {"steps": 4, "model_call_p50_ms": 500.0, "peak_memory_mb": 800.0}]
    reference = [{"steps": 2, "model_call_p50_ms": 900.0}, {"steps": 4, "model_call_p50_ms": 1500.0, "peak_memory_mb": 1600.0}]
    assert sweep.decompose(candidate) == {"per_step_ms": 100.0, "fixed_ms": 100.0}
    assert sweep.decompose(candidate[:1]) == {}
    compared = sweep.compare_media(candidate, reference, 5)
    assert compared["light"] == "green" and compared["speedup"] == 3.0 and compared["memory_ratio"] == 0.5
    assert sweep.compare_media(candidate, [{"steps": 4}], 5)["light"] == "white"
    rejected = [{"steps": 2, "model_call_p50_ms": None, "request_error_rate_avg": 100.0}, candidate[1]]
    partial = sweep.compare_media(rejected, reference, 5)
    assert partial["light"] == "green" and partial["notes"] == ["candidate failed at 2 steps"]
    assert sweep.decompose(rejected) == {}
    service_metrics = {"kind": "media", "endpoint": "image_generation", "prompts": 3, "requests": 3, "candidate": candidate,
          "reference": reference, "decomposition": {"candidate": sweep.decompose(candidate), "reference": {}},
          **compared}
    write_report(tmp_path, {"model": "m", "provenance": {}, "service_metrics": service_metrics})
    text = (tmp_path / "report.md").read_text()
    assert "AIPerf image_generation" in text and "100.0 ms per denoising step + 100.0 ms fixed" in text
    assert "| TRTMC | 4 | 500.000 |" in text


def test_perf_is_white_on_a_busy_gpu_or_a_fallback_reference_precision():
    from trtmc_aiperf_qual import judge

    fast = {"p50_ms": 1.0, "ci_percent": 0.1, "aggregation": "mean", "per_run_p50_ms": [1.0, 1.01, 0.99], "work": [[]]}
    slow = {"p50_ms": 10.0, "ci_percent": 0.1, "aggregation": "mean", "per_run_p50_ms": [10.0, 10.1, 9.9], "work": [[]]}
    ok = dict(margin_percent=5, max_ci_percent=5, outputs_match=True, output_reason="")
    assert judge.judge_performance(fast, slow, **ok)["light"] == "green"
    busy = judge.judge_performance({**fast, "gpu_busy_percent": 45}, slow, **ok)
    assert busy["light"] == "white" and "busy" in busy["reasons"][0]
    unmeasured = judge.judge_performance(fast, {**slow, "gpu_unmeasured_runs": 1}, **ok)  # nvidia-smi failed
    assert unmeasured["light"] == "white" and "not measured" in unmeasured["reasons"][0]
    fallback = judge.judge_performance(fast, {**slow, "precision": "fp32", "precision_fallback": "fp16: error"}, **ok)
    assert fallback["light"] == "white" and "fp32" in fallback["reasons"][0] and fallback["speedup"] == 10.0
    # eager in place of a failed torch.compile is a valid baseline, noted (a rejudge keeps the note)
    replaced = judge.judge_performance(fast, {**slow, "mode": "eager", "compile_fallback": "compile fp16: X"}, **ok)
    assert replaced["light"] == "green" and replaced["notes"] == ["native torch.compile failed; timed in eager mode: "
                                                                  "compile fp16: X"]


def test_perf_lights_come_from_the_speedup_interval():
    from trtmc_aiperf_qual import judge

    ok = dict(margin_percent=5, max_ci_percent=5, outputs_match=True, output_reason="")
    side = lambda runs: {"p50_ms": sum(runs) / len(runs), "aggregation": "mean", "per_run_p50_ms": runs, "work": [[]],  # noqa: E731
                         "ci_percent": judge.across_runs(runs)["ci_percent"]}
    # 94 ms +-4% against 100 ms +-4%: the point estimate is 6% faster, but the interval reaches 1.0: not green
    noisy = judge.judge_performance(side([90.2, 94.0, 97.8]), side([96.0, 100.0, 104.0]), **ok)
    assert noisy["light"] in ("white", "yellow") and noisy["speedup_interval90"][0] < 1.05
    steady = judge.judge_performance(side([94.0, 94.1, 93.9]), side([100.0, 100.1, 99.9]), **ok)
    assert steady["light"] == "green"
    slower = judge.judge_performance(side([110.0, 110.1, 109.9]), side([100.0, 100.1, 99.9]), **ok)
    assert slower["light"] == "red"
    level = judge.judge_performance(side([100.0, 100.1, 99.9]), side([100.0, 100.1, 99.9]), **ok)
    assert level["light"] == "yellow"
    single = judge.judge_performance(side([94.0]), side([100.0]), **ok)
    assert single["light"] == "white" and "two runs" in single["reasons"][0]


def test_perf_needs_the_same_work_on_every_timed_response():
    from trtmc_aiperf_qual import judge

    ok = dict(margin_percent=5, max_ci_percent=5, outputs_match=True, output_reason="")
    runs = {"aggregation": "mean", "ci_percent": 0.1}
    candidate = {**runs, "p50_ms": 1.0, "per_run_p50_ms": [1.0, 1.0, 1.0], "work": [[["output_tokens", 20]]]}
    native = {**runs, "p50_ms": 10.0, "per_run_p50_ms": [10.0, 10.0, 10.0], "work": [[["output_tokens", 20]]]}
    assert judge.judge_performance(candidate, native, **ok)["light"] == "green"
    shorter = {**candidate, "work": [[["output_tokens", 5]], [["output_tokens", 20]]]}
    result = judge.judge_performance(shorter, native, **ok)
    assert result["light"] == "white" and "work differs" in result["reasons"][0]
    # [1, 2, 1] vs [1, 2, 2] tokens: the same sets, but responses did different work
    varied = judge.judge_performance({**candidate, "work": [[["output_tokens", 1]], [["output_tokens", 2]]]},
                                     {**native, "work": [[["output_tokens", 1]], [["output_tokens", 2]]]}, **ok)
    assert varied["light"] == "white"
    unproven = judge.judge_performance({**candidate, "work_missing": 1}, native, **ok)
    assert unproven["light"] == "white" and "report no work" in unproven["reasons"][0]
    # Text: equal counts or equal texts (one backend counts the end-of-sequence token, the other does not)
    marian = {**candidate, "work": [judge.work_signature("generate", {"output_tokens": 7, "text": "Дом."})]}
    stripped = {**native, "work": [judge.work_signature("generate", {"output_tokens": 6, "text": "Дом."})]}
    assert judge.judge_performance(marian, stripped, **ok)["light"] == "green"
    diverged = {**native, "work": [judge.work_signature("generate", {"output_tokens": 6, "text": "Дом!"})]}
    assert judge.judge_performance(marian, diverged, **ok)["light"] == "white"
    # Each operation's evidence, from fields both backends report
    assert judge.work_signature("generate", {"output_tokens": 3, "text": "a  b"}) == (("output_tokens", 3), ("text", "a  b"))
    padded = {**native, "work": [judge.work_signature("generate", {"output_tokens": 20, "text": "a" + "\n" * 18 + "b"})]}
    short = {**candidate, "work": [judge.work_signature("generate", {"output_tokens": 2, "text": "a b"})]}
    assert judge.judge_performance(short, padded, **ok)["light"] == "white"  # whitespace is generated work
    assert judge.work_signature("generate", {"scores": [1]}) is None
    assert judge.work_signature("transcribe", {"text": " a  b "}) == (("output_tokens", None), ("text", " a  b "))
    media = {"media_digest": {"frames": 17, "height": 480, "width": 832}}
    assert judge.work_signature("generate_image", media) == (("frames_height_width", (17, 480, 832)),)
    assert judge.work_signature("generate_image", {"height": 480, "width": 832}) is None
    assert judge.work_signature("generate_audio", {"audio_digest": {"seconds": 1.234}}) == (("audio_10ms", 123),)
    assert judge.work_signature("classify", {"scores": [0.1]}) == ()


def test_perf_is_white_when_the_native_model_ran_at_another_precision():
    from trtmc_aiperf_qual import judge

    ok = dict(margin_percent=5, max_ci_percent=5, outputs_match=True, output_reason="")
    fast = {"p50_ms": 1.0, "ci_percent": 0.1, "aggregation": "mean", "per_run_p50_ms": [1.0, 1.01, 0.99], "work": [[]]}
    slow = {"p50_ms": 10.0, "ci_percent": 0.1, "aggregation": "mean", "per_run_p50_ms": [10.0, 10.1, 9.9], "work": [[]]}
    declared = judge.judge_performance(fast, {**slow, "precision": "bf16"}, candidate_precision="fp16", **ok)
    assert declared["light"] == "white" and "bf16" in declared["reasons"][0]
    assert judge.judge_performance(fast, {**slow, "precision": "fp16"}, candidate_precision="fp16", **ok)["light"] == "green"


def test_long_prompts_are_not_taken_for_asset_paths(tmp_path):
    long_prompt = "Context filler. " * 100
    assert bundles._absolute_assets([{"prompt": long_prompt}], tmp_path) == [{"prompt": long_prompt}]


def test_results_follow_the_owners_four_colours_on_the_catalog_request():
    def row(category, lights, acc=()):
        return {"category": category, "accuracy": list(acc),
                "perf": [{"request": f"m-{name}", "light": light} for name, light in lights.items()]}

    green = {"catalog": "green"}
    assert campaign.signal(row("pass", green)) == "green"
    assert campaign.signal(row("perf-issue", {"catalog": "green", "catalog-near-capacity": "yellow"})) == "green"
    assert campaign.signal(row("perf-issue", {"catalog": "yellow"})) == "yellow"  # about equal: a pass
    assert campaign.signal(row("perf-issue", {"catalog": "red"})) == "red"
    assert campaign.signal(row("perf-inconclusive", {"catalog": "white"})) == "white"
    assert campaign.signal(row("acc-inconclusive", green)) == "yellow"
    assert campaign.signal(row("acc-issue", green)) == "red"
    assert campaign.signal(row("not-comparable", green)) == "white"
    assert campaign.signal(row("error", green)) == "white" and campaign.signal(row("build-failed", {})) == "white"
    assert campaign.signal(row("smoke-fail", green)) == "white"
    wer = {"suite": "librispeech", "status": "fail", "metrics": {"trtmc_score": 50.0, "native_score": 10.0}}
    assert campaign.signal_reason("m", row("acc-issue", green, [wer])) == "librispeech: TRTMC worse than native beyond the margin"
    informational = {"suite": "replay", "status": "fail", "informational": True}
    assert campaign.signal(row("pass", green, [informational])) == "green"
    compiled = row("pass", green)
    compiled["perf"].append({"request": "m-catalog", "light": "red", "reference_mode": "compile"})
    assert campaign.signal(compiled) == "green"  # torch.compile timings are informational
    shown = campaign.reported_perf(row("pass", {"catalog": "green", "catalog-near-capacity": "red"}))
    assert [campaign.request_label("m", item) for item in shown] == ["catalog"]
    assert campaign.signal_reason("m", row("perf-issue", {"catalog": "yellow"})) == "catalog: TRTMC about equal to native"


def test_image_qualification_defaults_to_the_pinned_full_geneval_selection():
    from trtmc_aiperf_qual.models import model_suite, resolve_model
    from trtmc_aiperf_qual.config import load_suite

    environment = Environment({"repo": str(REPOSITORY), "bundle_root": "/bundles",
                               "runtime_root": "/rt", "worker": "/rt/worker", "serve_python": "/py"})
    model = resolve_model("qwen-image", environment)
    check = next(item for item in model["supplementary"] if item["check"] == "geneval")
    suite = model_suite(check["suite"], model)
    assert suite["suite"] == "geneval-full" and suite["selection"]["count"] >= 553
    assert suite["source"] == load_suite("geneval-200")["source"]  # same pinned corpus and labels
    assert check["gate"] == {"margin": 5.0}


@pytest.mark.parametrize("complete, matched, warning", [
    (True, 10, ""),
    (True, 8, "work differs or is unknown on 2/10 pairs"),
    (False, 8, "Native 10/10 timed; TRTMC 8/10 timed"),
])
def test_summary_surfaces_work_and_coverage_without_changing_the_verdict(tmp_path, complete, matched, warning):
    from trtmc_aiperf_qual import report, report_html

    out = tmp_path / "model"
    out.mkdir()
    item = {"request": "evaluation", "reference_mode": "eager", "kind": "natural_dataset", "gate": False,
            "complete": complete, "comparable": matched == 10, "pairs": 10, "matched_pairs": matched,
            "measurement_status": "measured" if complete else "partial", "light": "informational",
            "reference": {"p50_ms": 123, "requests": 10, "valid_requests": 10},
            "candidate": {"p50_ms": 45, "requests": 10, "valid_requests": 10 if complete else 8}}
    result = {"model": "model", "provenance": {}, "performance_source": "quality", "performance": [item],
              "accuracy": [{"suite": "evaluation", "status": "pass"}],
              "verdict": {"acc": "pass", "perf": item["measurement_status"], "category": "measured"}}
    report.write_report(out, result)
    text, _ = campaign.summary([tmp_path])
    rows, counts, rank = campaign.collect([tmp_path])
    page = report_html.render(rows, counts, rank, tmp_path / "summary.html").read_text()
    assert warning in text and warning in page
    assert "123 ms" in page and "45.0 ms" in page and "Speedup" not in page
    assert campaign.signal(rows["model"]) == "green"  # observed work never adds a performance gate


def test_historical_preset_labels_show_the_actual_request_count():
    item = {"request": "geneval-200", "kind": "natural_dataset",
            "candidate": {"requests": 553}, "reference": {"requests": 553}}
    assert campaign.request_label("model", item) == "geneval (553 requests)"
    assert campaign.request_label("model", {**item, "request": "mmlu-0shot"}) == "mmlu-0shot"
    assert campaign.request_label("model", {**item, "kind": "fixed"}) == "geneval-200"


def test_quality_dataset_timings_are_the_main_report_and_keep_their_benchmark_label(tmp_path):
    from trtmc_aiperf_qual import cli, report, report_html

    out = tmp_path / "qwen"
    out.mkdir()
    item = {"request": "mmlu-0shot", "reference_mode": "eager", "kind": "natural_dataset", "gate": False,
            "complete": True, "comparable": True, "light": "informational", "pairs": 2, "matched_pairs": 2,
            "reference": {"p50_ms": 123.0, "precision": "fp16"},
            "candidate": {"p50_ms": 45.0, "precision": "fp16"}}
    result = {"model": "qwen", "task": "text_generation", "performance_source": "quality", "provenance": {},
              "accuracy_source": "absolute", "accuracy": [{"suite": "mmlu-0shot", "source": "absolute", "status": "pass"}],
              "performance": [item], "verdict": {"acc": "pass", "perf": "measured", "category": "measured"}}
    model = {"absolute": [{"suite": "mmlu-0shot"}], "accuracy_source": "absolute", "performance": {}}
    (out / "model.json").write_text(json.dumps(model))
    report.write_report(out, result)
    rows, counts, rank = campaign.collect([tmp_path])
    assert campaign.reported_perf(rows["qwen"]) == [item]
    page = report_html.render(rows, counts, rank, tmp_path / "summary.html").read_text()
    assert "mmlu-0shot" in page and "123 ms" in page and "45.0 ms" in page
    assert "p50 of the catalog" not in page and "Speedup" not in page
    cli.rejudge_reports([out])
    saved = json.loads((out / "report.json").read_text())
    assert saved["verdict"]["perf"] == "measured" and saved["performance"] == [item]
