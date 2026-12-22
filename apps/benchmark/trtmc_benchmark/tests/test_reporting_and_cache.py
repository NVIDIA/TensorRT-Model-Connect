# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Behavioral controls for report evidence and managed bundle reuse."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import pytest

import trtmc_benchmark.builder as builder_module
from trtmc_benchmark.builder import BundleBuilder
from trtmc_benchmark.report import generate_collection_report, write_html_report
from trtmc_benchmark.types import BenchmarkError, MeasurementSpec, ModelDescriptor, ResolvedCase


def _cache_fixture(tmp_path: Path, monkeypatch):
    checkpoint = tmp_path / "snapshots" / ("a" * 40)
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text('{"model_type":"example"}')
    source = tmp_path / "family" / "__init__.py"
    source.parent.mkdir()
    source.write_text("BUILD_VERSION = 1\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"name":"example","precision":"fp16"}')
    monkeypatch.setattr(builder_module, "_resolve_model", lambda *_: checkpoint)
    monkeypatch.setattr(
        builder_module.importlib.util, "find_spec", lambda _: SimpleNamespace(origin=str(source))
    )
    monkeypatch.setattr(builder_module.tensorrt_model_connect, "__file__", str(source))
    calls = []

    def build(command, **_):
        if "inspect" in command:
            return subprocess.CompletedProcess(
                command, 0, json.dumps({"family": "example", "task": "text_generation"}), ""
            )
        calls.append(command)
        Path(command[command.index("-o") + 1]).write_bytes(b"built bundle")
        return subprocess.CompletedProcess(command, 0, "built", "")

    monkeypatch.setattr(builder_module.subprocess, "run", build)
    model = ModelDescriptor(
        "example",
        "example/model",
        "",
        "model.bundle",
        "example",
        "text_generation",
        "fp16",
        manifest,
        (),
        {"max_sequence_length": 64},
    )
    builder = BundleBuilder(tmp_path / "cache")
    case = ResolvedCase(
        "case",
        model,
        "case",
        builder.provisional_path(model),
        "generate",
        {"prompt": "Hello"},
        None,
        MeasurementSpec(1, 2),
        {},
    )
    return builder, case, source, checkpoint, calls


def test_managed_bundle_reuses_only_matching_recorded_build(tmp_path, monkeypatch):
    builder, case, _, _, calls = _cache_fixture(tmp_path, monkeypatch)
    _, built = builder.prepare([case], allow_build=True, rebuild=False, dry_run=False)
    _, reused = builder.prepare([case], allow_build=False, rebuild=False, dry_run=False)
    assert [built[0].status, reused[0].status] == ["built", "reused"]
    assert len(calls) == 1
    sidecar = case.bundle_path.with_suffix(".bundle.benchmark.json")
    assert str(tmp_path) not in sidecar.read_text()


def test_family_cli_default_change_invalidates_managed_bundle(tmp_path, monkeypatch):
    builder, case, source, _, calls = _cache_fixture(tmp_path, monkeypatch)
    # Keep argv unchanged: an omitted option still changes behavior when its
    # family-owned default changes.
    monkeypatch.setattr(
        builder_module, "_build_command",
        lambda _model, _checkpoint, bundle, _cases: ("builder", "-o", str(bundle)),
    )
    declaration = source.parent / "cli.json"
    descriptor = {
        "version": 1,
        "commands": [{
            "name": "build", "help": "Build one example", "executor": "python",
            "handler": "model:build",
            "arguments": [{"name": "batch", "flags": ["--batch"], "type": "int", "default": 1}],
        }],
    }
    declaration.write_text(json.dumps(descriptor))
    builder.prepare([case], allow_build=True, rebuild=False, dry_run=False)

    sibling = tmp_path / "other_family" / "cli.json"
    sibling.parent.mkdir()
    sibling.write_text(json.dumps(descriptor))
    _, reused = builder.prepare([case], allow_build=False, rebuild=False, dry_run=False)
    assert reused[0].status == "reused"

    descriptor["commands"][0]["arguments"][0]["default"] = 2
    declaration.write_text(json.dumps(descriptor))
    with pytest.raises(BenchmarkError, match="no matching immutable build identity"):
        builder.prepare([case], allow_build=False, rebuild=False, dry_run=False)
    _, rebuilt = builder.prepare([case], allow_build=True, rebuild=False, dry_run=False)
    assert rebuilt[0].status == "built"
    assert len(calls) == 2


@pytest.mark.parametrize(
    "change",
    ["manifest", "options", "source", "data", "checkpoint", "bundle", "bundle_preserved_mtime"],
)
def test_changed_inputs_cannot_reuse_managed_bundle(tmp_path, monkeypatch, change):
    builder, case, source, checkpoint, calls = _cache_fixture(tmp_path, monkeypatch)
    scales = source.parent / "fp8_activation_scales.json"
    scales.write_text('{"layer": 0.5}')
    builder.prepare([case], allow_build=True, rebuild=False, dry_run=False)
    if change == "manifest":
        case.model.manifest_path.write_text('{"name":"example","precision":"fp32"}')
    elif change == "options":
        case = replace(case, model=replace(case.model, build_settings={"max_sequence_length": 128}))
    elif change == "source":
        source.write_text("BUILD_VERSION = 2\n")
    elif change == "data":
        # A family data file the build reads, such as an FP8 scale table.
        scales.write_text('{"layer": null}')
    elif change == "checkpoint":
        checkpoint = checkpoint.parent / ("b" * 40)
        checkpoint.mkdir()
        monkeypatch.setattr(builder_module, "_resolve_model", lambda *_: checkpoint)
    elif change == "bundle_preserved_mtime":
        original = case.bundle_path.stat()
        # Cross the filesystem timestamp tick so ctime changes deterministically.
        time.sleep(0.01)
        case.bundle_path.write_bytes(b"x" * original.st_size)
        os.utime(case.bundle_path, ns=(original.st_atime_ns, original.st_mtime_ns))
        assert case.bundle_path.stat().st_size == original.st_size
        assert case.bundle_path.stat().st_mtime_ns == original.st_mtime_ns
        assert case.bundle_path.stat().st_ctime_ns != original.st_ctime_ns
    else:
        case.bundle_path.write_bytes(b"replacement bundle")
    with pytest.raises(BenchmarkError, match="no matching immutable build identity"):
        builder.prepare([case], allow_build=False, rebuild=False, dry_run=False)
    _, rebuilt = builder.prepare([case], allow_build=True, rebuild=False, dry_run=False)
    assert rebuilt[0].status == "built"
    assert len(calls) == 2


def test_family_tests_and_docs_do_not_invalidate_managed_bundle(tmp_path, monkeypatch):
    builder, case, source, _, calls = _cache_fixture(tmp_path, monkeypatch)
    builder.prepare([case], allow_build=True, rebuild=False, dry_run=False)
    (source.parent / "README.md").write_text("notes\n")
    (source.parent / "tests").mkdir()
    (source.parent / "tests" / "thresholds.json").write_text("{}")
    _, reused = builder.prepare([case], allow_build=False, rebuild=False, dry_run=False)
    assert reused[0].status == "reused"
    assert len(calls) == 1


def test_unreceipted_managed_bundle_does_not_silently_pass_no_build(tmp_path, monkeypatch):
    builder, case, _, _, calls = _cache_fixture(tmp_path, monkeypatch)
    case.bundle_path.parent.mkdir(parents=True)
    case.bundle_path.write_bytes(b"legacy cache bundle")
    with pytest.raises(BenchmarkError, match="no matching immutable build identity"):
        builder.prepare([case], allow_build=False, rebuild=False, dry_run=False)
    assert calls == []


def test_explicit_mutable_checkpoint_is_rebuilt_even_if_unchanged(tmp_path, monkeypatch):
    builder, case, _, checkpoint, calls = _cache_fixture(tmp_path, monkeypatch)
    builder.model_dirs[case.model.name] = checkpoint
    builder.prepare([case], allow_build=True, rebuild=False, dry_run=False)
    with pytest.raises(BenchmarkError, match="no matching immutable build identity"):
        builder.prepare([case], allow_build=False, rebuild=False, dry_run=False)
    builder.prepare([case], allow_build=True, rebuild=False, dry_run=False)
    assert len(calls) == 2
    assert not case.bundle_path.with_suffix(".bundle.benchmark.json").exists()


@pytest.mark.parametrize("actual", [
    {"family": "other", "task": "text_generation"},
    {"family": "example", "task": "text_continuation"},
])
def test_receipt_does_not_replace_bundle_identity_check(tmp_path, monkeypatch, actual):
    builder, case, _, _, calls = _cache_fixture(tmp_path, monkeypatch)
    builder.prepare([case], allow_build=True, rebuild=False, dry_run=False)
    original = case.bundle_path.read_bytes()
    monkeypatch.setattr(
        builder_module.subprocess, "run",
        lambda command, **_: subprocess.CompletedProcess(command, 0, json.dumps(actual), ""),
    )
    with pytest.raises(BenchmarkError, match="bundle identity mismatch"):
        builder.prepare([case], allow_build=False, rebuild=False, dry_run=False)
    assert case.bundle_path.read_bytes() == original
    assert len(calls) == 1


def test_explicit_bundle_inside_cache_cannot_be_rebuilt(tmp_path, monkeypatch):
    builder, case, _, _, calls = _cache_fixture(tmp_path, monkeypatch)
    builder.prepare([case], allow_build=True, rebuild=False, dry_run=False)
    case = case.with_values(bundle_is_explicit=True)
    with pytest.raises(BenchmarkError, match="cannot overwrite explicit bundle"):
        builder.prepare([case], allow_build=True, rebuild=True, dry_run=False)
    assert case.bundle_path.read_bytes() == b"built bundle"
    assert len(calls) == 1


def test_explicit_bundle_is_protected_across_manifest_groups(tmp_path, monkeypatch):
    builder, case, _, _, calls = _cache_fixture(tmp_path, monkeypatch)
    case.bundle_path.parent.mkdir(parents=True)
    case.bundle_path.write_bytes(b"user bundle")
    explicit = replace(
        case, model=replace(case.model, manifest_path=tmp_path / "other-manifest.json"),
        bundle_is_explicit=True,
    )
    with pytest.raises(BenchmarkError, match="cannot overwrite explicit bundle"):
        builder.prepare([case, explicit], allow_build=True, rebuild=True, dry_run=False)
    assert case.bundle_path.read_bytes() == b"user bundle"
    assert calls == []


def test_wrong_new_bundle_does_not_replace_cache_or_publish_receipt(tmp_path, monkeypatch):
    builder, case, _, _, calls = _cache_fixture(tmp_path, monkeypatch)
    case.bundle_path.parent.mkdir(parents=True)
    case.bundle_path.write_bytes(b"previous bundle")
    build = builder_module.subprocess.run

    def wrong_identity(command, **options):
        if "inspect" in command:
            return subprocess.CompletedProcess(
                command, 0, json.dumps({"family": "wrong", "task": case.model.task}), ""
            )
        return build(command, **options)

    monkeypatch.setattr(builder_module.subprocess, "run", wrong_identity)
    with pytest.raises(BenchmarkError, match="bundle identity mismatch"):
        builder.prepare([case], allow_build=True, rebuild=True, dry_run=False)
    assert case.bundle_path.read_bytes() == b"previous bundle"
    assert not case.bundle_path.with_suffix(".bundle.benchmark.json").exists()
    assert not list(case.bundle_path.parent.glob(".trtmc-bench-*.bundle"))
    assert len(calls) == 1


def test_dry_run_does_not_claim_bundle_identity_was_verified(tmp_path, monkeypatch):
    builder, case, _, _, calls = _cache_fixture(tmp_path, monkeypatch)
    case.bundle_path.parent.mkdir(parents=True)
    case.bundle_path.write_bytes(b"uninspected")
    case = case.with_values(bundle_is_explicit=True)

    def unexpected_inspection(*_, **__):
        pytest.fail("dry run must not require the native runtime")

    monkeypatch.setattr(builder_module.subprocess, "run", unexpected_inspection)
    _, records = builder.prepare([case], allow_build=False, rebuild=False, dry_run=True)
    assert records[0].status == "would_reuse"
    assert calls == []


@pytest.mark.parametrize("stdout", [
    "not json", "{}", "[]", "null",
    '{"family": "example", "task": "text_generation", "provenance": []}',
    '{"family": "example", "task": "text_generation", "provenance": "recorded"}',
])
def test_invalid_inspection_cannot_validate_an_explicit_bundle(tmp_path, monkeypatch, stdout):
    builder, case, _, _, _ = _cache_fixture(tmp_path, monkeypatch)
    case.bundle_path.parent.mkdir(parents=True)
    case.bundle_path.write_bytes(b"uninspected")
    monkeypatch.setattr(
        builder_module.subprocess, "run",
        lambda command, **_: subprocess.CompletedProcess(command, 0, stdout, ""),
    )
    with pytest.raises(BenchmarkError, match="invalid bundle inspection result"):
        builder.prepare(
            [case.with_values(bundle_is_explicit=True)],
            allow_build=False, rebuild=False, dry_run=False,
        )


_RECORDED = {
    "version": 1,
    "checkpoint": {"hf_id": "example/model", "revision": "a" * 40},
    "build": {"precision": "fp16", "max_sequence_length": 64},
}
_OMITTED = object()


def _inspection_reports(monkeypatch, provenance):
    """Report `provenance` from `trtmc inspect`; _OMITTED models an older inspector."""
    build = builder_module.subprocess.run

    def run(command, **options):
        if "inspect" not in command:
            return build(command, **options)
        info = {"family": "example", "task": "text_generation"}
        if provenance is not _OMITTED:
            info["provenance"] = provenance
        return subprocess.CompletedProcess(command, 0, json.dumps(info), "")

    monkeypatch.setattr(builder_module.subprocess, "run", run)


def _pinned(case):
    return replace(case, model=replace(case.model, hf_revision="a" * 40))


def test_prepared_bundles_carry_their_recorded_provenance(tmp_path, monkeypatch):
    builder, case, _, _, calls = _cache_fixture(tmp_path, monkeypatch)
    _inspection_reports(monkeypatch, _RECORDED)
    case = _pinned(case)
    _, built = builder.prepare([case], allow_build=True, rebuild=False, dry_run=False)
    _, reused = builder.prepare([case], allow_build=False, rebuild=False, dry_run=False)
    _, chosen = builder.prepare(
        [case.with_values(bundle_is_explicit=True)], allow_build=False, rebuild=False, dry_run=False
    )
    records = (*built, *reused, *chosen)
    assert [record.status for record in records] == ["built", "reused", "reused"]
    assert all(record.to_json()["provenance"] == _RECORDED for record in records)
    assert len(calls) == 1


@pytest.mark.parametrize("checkpoint", [
    {"hf_id": "example/model", "revision": "b" * 40},
    {"hf_id": "example/other", "revision": "a" * 40},
])
def test_bundle_recording_another_checkpoint_is_rejected(tmp_path, monkeypatch, checkpoint):
    builder, case, _, _, calls = _cache_fixture(tmp_path, monkeypatch)
    case = _pinned(case)
    case.bundle_path.parent.mkdir(parents=True)
    case.bundle_path.write_bytes(b"previous bundle")
    _inspection_reports(monkeypatch, {**_RECORDED, "checkpoint": checkpoint})
    with pytest.raises(BenchmarkError, match="bundle checkpoint mismatch"):
        builder.prepare([case], allow_build=True, rebuild=True, dry_run=False)
    assert case.bundle_path.read_bytes() == b"previous bundle"
    assert not case.bundle_path.with_suffix(".bundle.benchmark.json").exists()
    with pytest.raises(BenchmarkError, match="bundle checkpoint mismatch"):
        builder.prepare(
            [case.with_values(bundle_is_explicit=True)],
            allow_build=False, rebuild=False, dry_run=False,
        )
    assert len(calls) == 1


@pytest.mark.parametrize("provenance", [_OMITTED, None, {**_RECORDED, "checkpoint": None}])
def test_unverifiable_checkpoint_is_reported_without_rejection(tmp_path, monkeypatch, provenance):
    builder, case, _, _, _ = _cache_fixture(tmp_path, monkeypatch)
    case = _pinned(case)
    case.bundle_path.parent.mkdir(parents=True)
    case.bundle_path.write_bytes(b"user bundle")
    _inspection_reports(monkeypatch, provenance)
    _, chosen = builder.prepare(
        [case.with_values(bundle_is_explicit=True)], allow_build=False, rebuild=False, dry_run=False
    )
    assert chosen[0].status == "reused"
    assert chosen[0].provenance == (None if provenance is _OMITTED else provenance)


def test_explicit_model_directory_is_not_bound_to_the_manifest_checkpoint(tmp_path, monkeypatch):
    _, case, _, _, calls = _cache_fixture(tmp_path, monkeypatch)
    local = tmp_path / "local-model"
    local.mkdir()
    builder = BundleBuilder(tmp_path / "cache", model_dirs={"example": local})
    recorded = {**_RECORDED, "checkpoint": {"hf_id": "example/model", "revision": "b" * 40}}
    _inspection_reports(monkeypatch, recorded)
    _, built = builder.prepare([_pinned(case)], allow_build=True, rebuild=False, dry_run=False)
    assert built[0].status == "built" and built[0].provenance == recorded
    assert len(calls) == 1


def test_report_shows_the_measured_bundle_provenance(tmp_path):
    recorded = {**_RECORDED, "producer": {"source_revision": "d" * 40, "source_dirty": False}}
    run = _run(tmp_path / "new", "2")
    run["preparation"]["bundles"][0]["provenance"] = recorded
    (tmp_path / "new/result.json").write_text(json.dumps(run))
    _run(tmp_path / "old", "1")
    generate_collection_report([tmp_path], tmp_path / "report")
    document = (tmp_path / "report/report.html").read_text()
    assert "d" * 40 in document
    assert "&quot;bundle_provenance&quot;: {" in document
    assert "&quot;bundle_provenance&quot;: null" in document


def _run(root, run_id, schema="v2", scope="public_task_call_wall", p50=10.0):
    root.mkdir()
    case = root / "case"
    case.mkdir()
    (case / "resolved-case.json").write_text(
        json.dumps(
            {
                "bundle_path": str(root / "managed.bundle"),
                "request": {"prompt": "Hello", "max_new_tokens": 8},
                "model": {
                    "hf_id": "example/model",
                    "hf_revision": "a" * 40,
                    "precision": "fp16",
                    "build": {"max_sequence_length": 64},
                },
                "measurement": {
                    "warmup": 3,
                    "iterations": 10,
                    "telemetry": "off",
                    "telemetry_interval_ms": 1000,
                    "timing_scope": scope,
                    "asset_loading_included": False,
                },
            }
        )
    )
    (case / "observations.jsonl").write_text('{"runtime_e2e_wall_ms": 10.0}\n')
    payload = {
        "schema_version": "trtmc.benchmark-run/" + schema,
        "run_id": run_id,
        "status": "completed",
        "started_at": "2026-01-0" + run_id + "T00:00:00Z",
        "measurement_policy": {"timing_scope": scope, "load_excluded": True},
        "preparation": {
            "bundles": [
                {
                    "model": "example <model>",
                    "bundle": str(root / "managed.bundle"),
                    "build_identity": "c" * 64,
                }
            ]
        },
        "environment": {
            "hostname": "synthetic-host-secret",
            "worker": "/private/worker",
            "gpus": [
                {"name": "Example GPU", "driver_version": "1.0", "uuid": "synthetic-uuid-secret"}
            ],
            "python": "3.12",
        },
        "cells": [
            {
                "model": "example <model>",
                "name": "case",
                "operation": "generate",
                "status": "completed",
                "artifact_dir": "case",
                "timing_scope": scope,
                "asset_loading_included": False,
                "metrics": {"latency_ms": {"p50": p50, "p95": p50 + 2}, "tokens_per_s": 80.0},
            }
        ],
    }
    (root / "result.json").write_text(json.dumps(payload))
    return payload


def test_report_preserves_legacy_contract_and_exposes_metrics_and_evidence(tmp_path):
    _run(tmp_path / "old", "1", "v1", "public_pipeline_call_wall")
    _run(tmp_path / "new", "2")
    report, warnings = generate_collection_report([tmp_path], tmp_path / "report")
    document = (tmp_path / "report/report.html").read_text()
    assert not warnings
    assert {run["schema_version"] for run in report["runs"]} == {
        "trtmc.benchmark-run/v1",
        "trtmc.benchmark-run/v2",
    }
    for value in (
        "10.000 ms",
        "12.000 ms",
        "80.000 tokens_per_s",
        "public_pipeline_call_wall",
        "public_task_call_wall",
        "Example GPU",
        "Resolved inputs / reproduction",
        "Task quality is not evaluated",
        'id="filter"',
    ):
        assert value in document
    assert "../old/case/observations.jsonl" in document
    assert "example &lt;model&gt;" in document
    assert "synthetic-host-secret" not in document
    assert "synthetic-uuid-secret" not in document
    assert "/private/worker" not in document
    assert "% vs" not in document


def test_report_transports_head_score_metrics_without_embedding_claims(tmp_path):
    root = tmp_path / "head"
    run = _run(root, "1")
    run["cells"][0]["operation"] = "head_scores"
    run["cells"][0]["metrics"] = {
        "latency_ms": {"p50": 10.0, "p95": 11.0},
        "head_score_tensors_per_s": 100.0, "head_score_values_per_s": 400.0,
    }
    (root / "result.json").write_text(json.dumps(run))
    report, warnings = generate_collection_report([root], tmp_path / "report")
    document = (tmp_path / "report/report.html").read_text()
    assert not warnings
    assert "400.000 head_score_values_per_s" in document
    assert "100.000 head_score_tensors_per_s" in document
    assert "embedding_vectors_per_s" not in document
    assert report["cells"][0]["operation"] == "head_scores"
    assert "% vs" not in document


def test_history_compares_only_matching_workloads_and_timing(tmp_path):
    _run(tmp_path / "first", "1", p50=10.0)
    _run(tmp_path / "second", "2", p50=8.0)
    _, _ = generate_collection_report([tmp_path], tmp_path / "report")
    assert "-20.0% vs 1" in (tmp_path / "report/report.html").read_text()
    changed = tmp_path / "second/case/resolved-case.json"
    request = json.loads(changed.read_text())
    request["request"]["max_new_tokens"] = 16
    changed.write_text(json.dumps(request))
    generate_collection_report([tmp_path], tmp_path / "report")
    assert "% vs" not in (tmp_path / "report/report.html").read_text()


def test_secondary_task_does_not_rebuild_same_bundle(tmp_path, monkeypatch):
    builder, case, _, _, calls = _cache_fixture(tmp_path, monkeypatch)
    builder.prepare([case], allow_build=True, rebuild=False, dry_run=False)
    selected = replace(case, selected_task="text_summarization")
    _, reused = builder.prepare([selected], allow_build=False, rebuild=False, dry_run=False)
    assert reused[0].status == "reused" and len(calls) == 1
    assert selected.model.task == case.model.task


def test_history_separates_tasks_with_same_bundle_operation_and_inputs(tmp_path):
    _run(tmp_path / "first", "1", p50=10.0)
    _run(tmp_path / "second", "2", p50=8.0)
    for directory, task in (("first", "text_to_pooled_features"), ("second", "text_to_token_features")):
        path = tmp_path / directory / "case/resolved-case.json"
        resolved = json.loads(path.read_text())
        resolved["selected_task"] = task
        path.write_text(json.dumps(resolved))
    generate_collection_report([tmp_path], tmp_path / "report")
    document = (tmp_path / "report/report.html").read_text()
    assert "% vs" not in document
    assert "text_to_pooled_features" in document and "text_to_token_features" in document


@pytest.mark.parametrize(
    "section, field, replacement",
    [
        ("model", "hf_id", "example/different-model"),
        ("model", "hf_revision", "b" * 40),
        ("measurement", "warmup", 0),
        ("measurement", "iterations", 100),
        ("measurement", "telemetry", "auto"),
        ("measurement", "telemetry_interval_ms", 500),
        ("measurement", "timing_scope", "different_scope"),
        ("measurement", "asset_loading_included", True),
    ],
)
def test_history_does_not_compare_changed_checkpoint_or_measurement(
    tmp_path, section, field, replacement
):
    _run(tmp_path / "first", "1", p50=10.0)
    _run(tmp_path / "second", "2", p50=8.0)
    changed = tmp_path / "second/case/resolved-case.json"
    resolved = json.loads(changed.read_text())
    resolved[section][field] = replacement
    changed.write_text(json.dumps(resolved))

    generate_collection_report([tmp_path], tmp_path / "report")

    document = (tmp_path / "report/report.html").read_text()
    assert "% vs" not in document
    assert "10.000 ms" in document and "8.000 ms" in document


@pytest.mark.parametrize("schema", ["v1", "v2"])
@pytest.mark.parametrize(
    "section, field, replacement",
    [
        ("model", "hf_id", None),
        ("model", "hf_revision", None),
        ("model", "hf_revision", "main"),
        ("measurement", "warmup", None),
        ("measurement", "iterations", None),
        ("measurement", "telemetry", None),
        ("measurement", "telemetry_interval_ms", None),
        ("measurement", "timing_scope", None),
        ("measurement", "asset_loading_included", None),
    ],
)
def test_history_keeps_incomplete_or_unpinned_records_readable_without_delta(
    tmp_path, schema, section, field, replacement
):
    for name, run_id, p50 in (("first", "1", 10.0), ("second", "2", 8.0)):
        _run(tmp_path / name, run_id, schema=schema, p50=p50)
        path = tmp_path / name / "case/resolved-case.json"
        resolved = json.loads(path.read_text())
        if replacement is None:
            del resolved[section][field]
        else:
            resolved[section][field] = replacement
        path.write_text(json.dumps(resolved))

    report, warnings = generate_collection_report([tmp_path], tmp_path / "report")

    document = (tmp_path / "report/report.html").read_text()
    assert not warnings and report["summary"]["runs"] == 2
    assert "% vs" not in document
    assert "10.000 ms" in document and "8.000 ms" in document


@pytest.mark.parametrize("change", ["local", "external", "other_bundle", "other_model", "legacy"])
def test_history_requires_the_current_bundle_to_have_an_immutable_build_identity(tmp_path, change):
    for name, run_id, p50 in (("first", "1", 10.0), ("second", "2", 8.0)):
        payload = _run(tmp_path / name, run_id, p50=p50)
        receipt = payload["preparation"]["bundles"][0]
        if change in {"local", "external"}:
            receipt["build_identity"] = None
        elif change == "other_bundle":
            receipt["bundle"] += ".other"
        elif change == "other_model":
            receipt["model"] += " other"
        else:
            del payload["preparation"]
        (tmp_path / name / "result.json").write_text(json.dumps(payload))

    report, warnings = generate_collection_report([tmp_path], tmp_path / "report")

    document = (tmp_path / "report/report.html").read_text()
    assert not warnings and report["summary"]["runs"] == 2
    assert "% vs" not in document
    assert "10.000 ms" in document and "8.000 ms" in document
    assert "local checkpoints, external bundles" in document


def test_resolved_case_records_the_declared_checkpoint_revision(tmp_path, monkeypatch):
    _, case, _, _, _ = _cache_fixture(tmp_path, monkeypatch)
    case = replace(case, model=replace(case.model, hf_revision="a" * 40))
    assert case.to_json()["model"]["hf_revision"] == "a" * 40


def test_legacy_result_without_id_remains_renderable(tmp_path):
    payload = _run(tmp_path / "old", "1", "v1", "public_pipeline_call_wall")
    del payload["run_id"]
    (tmp_path / "old/result.json").write_text(json.dumps(payload))
    report, _ = generate_collection_report([tmp_path / "old"], tmp_path / "report")
    assert report["runs"][0]["run_id"].startswith("legacy-")
    assert report["runs"][0]["schema_version"] == "trtmc.benchmark-run/v1"


def test_report_does_not_link_artifacts_outside_the_case_root(tmp_path):
    payload = _run(tmp_path / "run", "1")
    payload["cells"][0]["artifact_dir"] = "../outside"
    write_html_report(payload, tmp_path / "run/report.html")
    assert "../outside" not in (tmp_path / "run/report.html").read_text()


@pytest.mark.parametrize("collection", [False, True])
def test_report_audio_is_playable_and_portable_with_visible_input(tmp_path, collection):
    from html.parser import HTMLParser
    import wave

    payload = _run(tmp_path / "run", "1")
    case = tmp_path / "run/case"
    audio = case / 'spoken <answer>.wav'
    with wave.open(str(audio), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x00\x00\x00\x40")
    resolved_path = case / "resolved-case.json"
    resolved = json.loads(resolved_path.read_text())
    resolved["request"] = {"prompt": "Read <script>alert('input')</script> aloud."}
    resolved_path.write_text(json.dumps(resolved))
    payload["cells"][0]["output_summary"] = {"audio_artifact": audio.name, "output_samples": 2}
    (tmp_path / "run/result.json").write_text(json.dumps(payload))
    # Move the run before rendering: no original machine path may be required.
    moved = tmp_path / "archived"
    (tmp_path / "run").rename(moved)
    if collection:
        generate_collection_report([moved], tmp_path / "collection")
        report_path = tmp_path / "collection/report.html"
    else:
        report_path = moved / "report.html"
        write_html_report(payload, report_path)

    class Media(HTMLParser):
        def __init__(self):
            super().__init__()
            self.audio = []

        def handle_starttag(self, tag, attrs):
            if tag == "audio":
                self.audio.append(dict(attrs))

    document = report_path.read_text()
    parser = Media()
    parser.feed(document)
    assert len(parser.audio) == 1
    player = parser.audio[0]
    assert "controls" in player and player["preload"] == "none"
    expected = ("../archived/" if collection else "") + "case/spoken%20%3Canswer%3E.wav"
    assert player["src"] == expected
    assert "Input text" in document and "Output audio" in document
    assert "&lt;script&gt;alert(&#x27;input&#x27;)&lt;/script&gt;" in document
    assert "<script>alert('input')</script>" not in document
    assert str(tmp_path) not in document
    assert document.index("<audio ") < document.index("<details><summary>Evidence and reproduction")


@pytest.mark.parametrize("collection", [False, True])
def test_dialogue_report_shows_actual_input_and_ordered_output_events(tmp_path, collection):
    from html.parser import HTMLParser
    import wave

    payload = _run(tmp_path / "run", "1")
    case = tmp_path / "run/case"
    for name in ("input.wav", "reply-one.wav", "reply-two.wav"):
        with wave.open(str(case / name), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(b"\x00\x00\x00\x40")
    payload["cells"][0]["output_summary"] = {
        "input_audio_artifact": "input.wav",
        "system_prompt": "Say <hello>",
        "events": [
            {"kind": "user_transcript", "epoch": 1, "sequence": 0, "text": "Question <input>"},
            {"kind": "agent_text", "epoch": 1, "sequence": 1, "text": "First <answer>"},
            {"kind": "agent_audio", "epoch": 1, "sequence": 2, "audio_samples": 2},
            {"kind": "function_call", "epoch": 2, "sequence": 0,
             "tool_call": {"call_id": "call<1>", "name": "lookup", "arguments_json": '{"q":"<x>"}', "state": "complete"}},
            {"kind": "agent_audio", "epoch": 2, "sequence": 1, "audio_samples": 2},
            {"kind": "error", "epoch": 2, "sequence": 2, "text": "Tool <failed>"},
        ],
        "event_audio_artifacts": [None, None, "reply-one.wav", None, "reply-two.wav", None],
    }
    (tmp_path / "run/result.json").write_text(json.dumps(payload))
    moved = tmp_path / "archived"
    (tmp_path / "run").rename(moved)
    if collection:
        generate_collection_report([moved], tmp_path / "collection")
        report_path = tmp_path / "collection/report.html"
    else:
        report_path = moved / "report.html"
        write_html_report(payload, report_path)

    class Players(HTMLParser):
        def __init__(self):
            super().__init__()
            self.sources = []

        def handle_starttag(self, tag, attrs):
            if tag == "audio":
                self.sources.append(dict(attrs)["src"])

    document = report_path.read_text()
    players = Players()
    players.feed(document)
    prefix = "../archived/" if collection else ""
    assert players.sources == [prefix + "case/" + name for name in ("input.wav", "reply-one.wav", "reply-two.wav")]
    assert "Input audio" in document and "Speech events" in document
    assert "Question &lt;input&gt;" in document and "First &lt;answer&gt;" in document
    assert "Tool &lt;failed&gt;" in document and "Say &lt;hello&gt;" in document
    assert "lookup" in document and "call&lt;1&gt;" in document and "&lt;x&gt;" in document
    assert "epoch 1" in document and "epoch 2" in document
    assert document.index("Question &lt;input&gt;") < document.index("First &lt;answer&gt;") < document.index("reply-one.wav") < document.index("lookup") < document.index("reply-two.wav") < document.index("Tool &lt;failed&gt;")
    assert str(tmp_path) not in document


def test_dialogue_report_never_plays_uncontained_or_missing_event_audio(tmp_path):
    payload = _run(tmp_path / "run", "1")
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"not an audio fixture")
    payload["cells"][0]["output_summary"] = {
        "input_audio_artifact": str(outside),
        "events": [
            {"kind": "agent_text", "epoch": 1, "sequence": 0, "text": "Still readable"},
            {"kind": "agent_audio", "epoch": 1, "sequence": 1, "audio_samples": 2},
            {"kind": "agent_audio", "epoch": 1, "sequence": 2, "audio_samples": 2},
        ],
        "event_audio_artifacts": [None, str(outside), "missing.wav"],
    }
    path = tmp_path / "run/report.html"
    write_html_report(payload, path)
    document = path.read_text()
    assert "Still readable" in document
    assert "<audio " not in document and "outside.wav" not in document
    assert "Input audio: artifact unavailable" in document
    assert "Audio event: artifact unavailable" in document


@pytest.mark.parametrize("kind", ["outside", "symlink", "missing", "remote", "failed", "wrong_format"])
def test_report_audio_never_embeds_uncontained_or_unproduced_files(tmp_path, kind):
    payload = _run(tmp_path / "run", "1")
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"not a case artifact")
    case = tmp_path / "run/case"
    path = case / "output.wav"
    if kind == "symlink":
        path.symlink_to(outside)
    elif kind == "failed":
        path.write_bytes(b"stale output")
        payload["cells"][0]["status"] = "failed"
    raw = str(outside) if kind == "outside" else path.name
    if kind == "remote":
        raw = "https://example.invalid/private.wav"
    if kind == "wrong_format":
        raw = "not-audio.html"
        (case / raw).write_text("<script>not audio</script>")
    payload["cells"][0]["output_summary"] = {"audio_artifact": raw, "output_samples": 2}
    write_html_report(payload, tmp_path / "run/report.html")
    document = (tmp_path / "run/report.html").read_text()
    assert "<audio " not in document
    assert str(outside) not in document and "example.invalid" not in document


def test_report_explicit_empty_audio_has_no_broken_player(tmp_path):
    payload = _run(tmp_path / "run", "1")
    payload["cells"][0]["output_summary"] = {"audio_artifact": None, "output_samples": 0}
    write_html_report(payload, tmp_path / "run/report.html")
    document = (tmp_path / "run/report.html").read_text()
    assert "Output audio: empty (0 samples)" in document
    assert "<audio " not in document


def test_report_shows_text_and_ordered_image_video_outputs(tmp_path):
    from html.parser import HTMLParser

    payload = _run(tmp_path / "run", "1")
    case = tmp_path / "run/case"
    names = ["source.png", "first.png", "second.png", "third.png"]
    for name in names:
        (case / name).write_bytes(b"PNG reference fixture; decoding is tested by the native writer")
    resolved_path = case / "resolved-case.json"
    resolved = json.loads(resolved_path.read_text())
    resolved["request"] = {"prompt": ["first <input>", "second & input"]}
    resolved_path.write_text(json.dumps(resolved))
    payload["cells"][0]["output_summary"] = {
        "text": "result <tag>", "input_image_artifacts": [names[0]],
        "image_artifacts": [names[1]], "frame_artifacts": names[1:],
        "timestamps_seconds": [0.0, 0.1, 0.3],
    }
    write_html_report(payload, tmp_path / "run/report.html")
    document = (tmp_path / "run/report.html").read_text()

    class Images(HTMLParser):
        def __init__(self):
            super().__init__()
            self.sources = []

        def handle_starttag(self, tag, attrs):
            if tag == "img":
                attributes = dict(attrs)
                assert attributes["loading"] == "lazy"
                self.sources.append(attributes["src"])

    images = Images()
    images.feed(document)
    assert images.sources == ["case/source.png", "case/first.png", "case/first.png",
                              "case/second.png", "case/third.png"]
    assert "Input images" in document and "Output images" in document and "Output video frames" in document
    assert "Output text" in document and "result &lt;tag&gt;" in document
    assert "first &lt;input&gt;" in document and "second &amp; input" in document
    assert "Frame 2 · 0.300 s" in document
    assert "FPS" not in document


def test_report_image_artifacts_obey_case_boundary_and_do_not_invent_time(tmp_path):
    payload = _run(tmp_path / "run", "1")
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside")
    (tmp_path / "run/case/link.png").symlink_to(outside)
    (tmp_path / "run/case/last.png").write_bytes(b"inside")
    (tmp_path / "run/case/not-image.svg").write_text("<svg/>")
    payload["cells"][0]["output_summary"] = {
        "image_artifacts": [str(outside), "link.png", "missing.png", "not-image.svg"],
        "frame_artifacts": ["last.png"], "timestamps_seconds": [],
    }
    write_html_report(payload, tmp_path / "run/report.html")
    document = (tmp_path / "run/report.html").read_text()
    assert document.count("<img ") == 1
    assert 'src="case/last.png"' in document
    assert "outside.png" not in document and "link.png" not in document
    assert "Output images: 4 artifact(s) unavailable" in document
    assert "Frame 0</figcaption>" in document and "Frame 0 ·" not in document


def test_build_reads_a_family_prepared_checkpoint(tmp_path, monkeypatch):
    import sys
    import types

    from trtmc_benchmark import builder

    module = types.ModuleType("families.fake_family.convert_checkpoint")
    module.prepare = lambda model_dir, destination: destination
    monkeypatch.setitem(sys.modules, "families.fake_family.convert_checkpoint", module)
    monkeypatch.setattr(builder.importlib.util, "find_spec",
                        lambda name: types.SimpleNamespace(name=name) if "fake_family" in name else None)
    assert builder._buildable_model_dir("fake_family", tmp_path, tmp_path / "out") == tmp_path / "out"
    assert builder._buildable_model_dir("plain_family", tmp_path, tmp_path / "out") == tmp_path


def test_build_reports_a_failed_checkpoint_preparation(tmp_path, monkeypatch):
    import sys
    import types

    from trtmc_benchmark import builder
    from trtmc_benchmark.types import BenchmarkError

    def prepare(model_dir, destination):
        raise FileNotFoundError("pytorch_model.bin")

    module = types.ModuleType("families.fake_family.convert_checkpoint")
    module.prepare = prepare
    monkeypatch.setitem(sys.modules, "families.fake_family.convert_checkpoint", module)
    monkeypatch.setattr(builder.importlib.util, "find_spec", lambda name: types.SimpleNamespace(name=name))
    with pytest.raises(BenchmarkError, match="cannot prepare the fake_family checkpoint"):
        builder._buildable_model_dir("fake_family", tmp_path, tmp_path / "out")


def test_build_stages_the_manifest_external_files_beside_the_checkpoint(tmp_path):
    from trtmc_benchmark import builder
    from trtmc_benchmark.types import BenchmarkError

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    public = tmp_path / "public-tokenizer.json"
    public.write_text('{"tokens": 1}')
    manifest = tmp_path / "model.json"
    manifest.write_text(json.dumps({"external_files": [{"path": "tokenizer.json", "url": public.as_uri()}]}))
    staged = builder._with_external_files(manifest, checkpoint, tmp_path / "staged")
    assert staged == tmp_path / "staged"
    assert (staged / "config.json").resolve() == (checkpoint / "config.json").resolve()
    assert (staged / "tokenizer.json").read_text() == '{"tokens": 1}'
    assert not (checkpoint / "tokenizer.json").exists()
    (checkpoint / "tokenizer.json").write_text("{}")  # present in the checkpoint: used as is
    assert builder._with_external_files(manifest, checkpoint, tmp_path / "other") == checkpoint
    (tmp_path / "plain.json").write_text("{}")
    assert builder._with_external_files(tmp_path / "plain.json", checkpoint, tmp_path / "other") == checkpoint
    manifest.write_text(json.dumps({"external_files": [{"path": "../escape", "url": public.as_uri()}]}))
    with pytest.raises(BenchmarkError, match="relative path"):
        builder._with_external_files(manifest, checkpoint, tmp_path / "other")


def test_build_stages_manifest_hf_dependencies_into_env_records(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from trtmc_benchmark import builder
    from trtmc_benchmark.types import BenchmarkError

    rev_a = "a" * 40
    rev_b = "b" * 40
    snap_a = tmp_path / "snapshots" / rev_a
    snap_b = tmp_path / "snapshots" / rev_b
    snap_a.mkdir(parents=True)
    snap_b.mkdir(parents=True)

    calls: list[tuple[str, str | None, bool]] = []

    def fake_snapshot_download(*, repo_id: str, revision: str | None = None, local_files_only: bool = False):
        calls.append((repo_id, revision, local_files_only))
        return str(snap_a if repo_id == "org/dep-a" else snap_b)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=fake_snapshot_download))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    manifest = tmp_path / "model.json"
    manifest.write_text(json.dumps({
        "hf_dependencies": [
            {"repo_id": "org/dep-a", "revision": rev_a},
            {"repo_id": "org/dep-a", "revision": rev_a},  # deduplicated
            {"repo_id": "org/dep-b"},
        ]
    }))
    records = builder._stage_hf_dependencies(manifest)
    assert calls == [("org/dep-a", rev_a, False), ("org/dep-b", None, False)]
    assert records == [
        {"repo_id": "org/dep-a", "requested_revision": rev_a, "resolved_revision": rev_a, "path": str(snap_a)},
        {"repo_id": "org/dep-b", "requested_revision": None, "resolved_revision": rev_b, "path": str(snap_b)},
    ]

    plain = tmp_path / "plain.json"
    plain.write_text("{}")
    assert builder._stage_hf_dependencies(plain) == []

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"hf_dependencies": [{"repo_id": ""}]}))
    with pytest.raises(BenchmarkError, match="repo_id") as exc:
        builder._stage_hf_dependencies(bad)
    assert exc.value.stage == "build" and exc.value.code == "invalid_manifest"

    # Offline mode skips uncached optional deps rather than aborting pre-build.
    def fail_download(*, repo_id: str, revision: str | None = None, local_files_only: bool = False):
        raise FileNotFoundError(f"missing {repo_id}")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=fail_download))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert builder._stage_hf_dependencies(manifest) == []

    # Online fetch errors carry structured stage/domain/code fields.
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with pytest.raises(BenchmarkError, match="cannot download hf_dependency") as online_exc:
        builder._stage_hf_dependencies(manifest)
    assert online_exc.value.stage == "build"
    assert online_exc.value.domain == "benchmark"
    assert online_exc.value.code == "asset_fetch_failed"
