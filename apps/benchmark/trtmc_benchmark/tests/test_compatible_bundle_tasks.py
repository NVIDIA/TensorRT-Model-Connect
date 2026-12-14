# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
from dataclasses import replace

import pytest

from tensorrt_model_connect import BuildRequest, provenance as core_provenance

from trtmc_benchmark import builder, catalog
from trtmc_benchmark.types import BenchmarkError


@pytest.fixture
def profile(tmp_path, monkeypatch):
    manifest = tmp_path / "families/sample/tests/manifests/sample.json"
    manifest.parent.mkdir(parents=True)
    primary, legacy = "text_continuation", "text_generation"
    spec = {"arguments": [{"name": "task", "type": "string", "flags": ["--task"],
                           "choices": [primary, legacy], "default": primary}]}
    monkeypatch.setattr(catalog, "family_build_spec", lambda family: spec if family == "sample" else None)
    raw = {"name": "sample", "family": "sample", "task": primary, "compatible_bundle_tasks": [legacy],
           "bundle": "sample.bundle", "precision": "fp32", "hf_id": "owner/example", "hf_revision": "revision-a",
           "testcases": [{"name": "sample", "prompt": "hello"}]}
    manifest.write_text(json.dumps(raw))
    return manifest, raw, catalog.ManifestCatalog(tmp_path / "families")


def test_explicit_compatible_primary_selects_the_manifest_task(profile, tmp_path, monkeypatch):
    _, _, registry = profile
    plan = tmp_path / "old.bundle"
    plan.touch()
    (tmp_path / "trtmc").touch()
    model = registry.resolve("sample")
    checkpoint = {"hf_id": model.hf_id, "revision": model.hf_revision}
    build = core_provenance.build_inputs(BuildRequest(tmp_path, plan, "sample", "text_generation", "fp32"))
    provenance = {"checkpoint": checkpoint, "build": build}
    info = {"family": "sample", "task": "text_generation", "backend": "trt", "provenance": provenance}
    monkeypatch.setattr(builder.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, json.dumps(info), ""))
    requested = catalog.resolve_case(model, plan).with_values(runtime_root=tmp_path, bundle_is_explicit=True)
    manager = builder.BundleBuilder(tmp_path / "cache")
    (case,), (record,) = manager.prepare([requested], allow_build=False, rebuild=False, dry_run=False)
    assert record.provenance == provenance and record.compatible_primary == "text_generation"
    assert case.model.task == "text_continuation"
    worker = case.worker_request()
    assert (worker["expected_family"], worker["expected_task"], worker["selected_task"]) == (
        "sample", "text_generation", "text_continuation")
    with pytest.raises(BenchmarkError, match="bundle identity mismatch"):
        manager.prepare([requested.with_values(bundle_is_explicit=False)], allow_build=False, rebuild=False, dry_run=False)
    for key, value, reason in [("family", "foreign", "identity mismatch"), ("task", "other_task", "identity mismatch"),
                               ("provenance", None, "checkpoint identity"),
                               ("provenance", {"checkpoint": {**checkpoint, "revision": "different"}}, "checkpoint mismatch"),
                               ("provenance", {"checkpoint": {**checkpoint, "hf_id": "owner/different"}}, "checkpoint mismatch")]:
        old = info[key]
        info[key] = value
        with pytest.raises(BenchmarkError, match=reason):
            manager.prepare([requested], allow_build=False, rebuild=False, dry_run=False)
        info[key] = old
    with pytest.raises(BenchmarkError, match="bundle identity mismatch"):
        manager.prepare([requested, requested.with_values(bundle_is_explicit=False)],
                        allow_build=False, rebuild=False, dry_run=False)
    for name, changed in (("precision", "bf16"), ("quantization", "int4_awq"), ("max_sequence_length", 256),
                         ("tensor_parallel_size", 4), ("context_parallel_size", 2), ("dynamic_kv_cache", True)):
        info["provenance"] = {**provenance, "build": {**build, name: changed}}
        with pytest.raises(BenchmarkError, match="build settings mismatch"):
            manager.prepare([requested], allow_build=False, rebuild=False, dry_run=False)
    for stored in (None, "none"):
        info["provenance"] = {**provenance, "build": {**build, "quantization": stored}}
        for selected in (None, "none"):
            variant = replace(model, build_settings={**model.build_settings, "quantization": selected})
            alternate = replace(requested, model=variant)
            _, (matched,) = manager.prepare([alternate], allow_build=False, rebuild=False, dry_run=False)
            assert matched.compatible_primary == "text_generation"
            assert matched.provenance["build"]["quantization"] == stored
    info["provenance"] = provenance
    info["backend"] = "other"
    with pytest.raises(BenchmarkError, match="build settings mismatch"):
        manager.prepare([requested], allow_build=False, rebuild=False, dry_run=False)
    info["backend"] = "trt"
    info["task"] = model.task
    _, (ordinary,) = manager.prepare([requested], allow_build=False, rebuild=False, dry_run=False)
    assert ordinary.compatible_primary is None


@pytest.mark.parametrize("bad", ["text_generation", ["undisclosed"], ["text_continuation"], ["text_generation"]*2, [42]])
def test_compatible_headers_must_be_family_build_choices(profile, bad):
    manifest, raw, registry = profile
    manifest.write_text(json.dumps({**raw, "compatible_bundle_tasks": bad}))
    with pytest.raises(BenchmarkError, match="compatible_bundle_tasks"):
        registry.resolve(str(manifest))


def test_null_controls_use_the_family_command_defaults(profile, tmp_path, monkeypatch):
    manifest, raw, registry = profile
    spec = catalog.family_build_spec("sample")
    spec["arguments"].extend([
        {"name": "model", "type": "path"},
        {"name": "output", "type": "path", "flags": ["--output"]},
        {"name": "max_sequence_length", "type": "int", "flags": ["--limit"], "default": 4096},
        {"name": "backend", "type": "string", "flags": ["--backend"], "default": "trt"},
    ])
    monkeypatch.setattr(builder, "family_build_spec", catalog.family_build_spec)
    raw["build"] = {"max_sequence_length": None, "backend": None}
    manifest.write_text(json.dumps(raw))
    model = registry.resolve("sample")
    bundle = tmp_path / "old.bundle"
    argv = builder._build_command(model, tmp_path, bundle, ())
    assert "--limit" not in argv and "--backend" not in argv
    inputs = core_provenance.build_inputs(BuildRequest(tmp_path, bundle, "sample", "text_generation", "fp32",
                                                       max_sequence_length=4096))
    builder._validate_alternate_profile(model, {"backend": "trt"}, {"build": inputs})
    for value in (None, 1024):
        with pytest.raises(BenchmarkError, match="build settings mismatch"):
            builder._validate_alternate_profile(model, {"backend": "trt"},
                                                {"build": {**inputs, "max_sequence_length": value}})
