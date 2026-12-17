# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the agent's discovery command without Hub or TensorRT packages."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[5]
PROBE = Path(__file__).resolve().parents[1] / "helpers/probe.py"
MODEL = "org/example-embedding"
REVISION = "a" * 40
PIN = {"repository": "example/reference", "revision": "f" * 40}


@pytest.fixture(scope="module")
def probe_cli(tmp_path_factory):
    # The CLI discovers families relative to its own resolved path.
    root = tmp_path_factory.mktemp("checkout")
    script = root / PROBE.relative_to(ROOT)
    script.parent.mkdir(parents=True)
    shutil.copyfile(PROBE, script)
    (root / "core").symlink_to(ROOT / "core", target_is_directory=True)

    example = root / "families/example"
    manifests = example / "tests/manifests"
    manifests.mkdir(parents=True)
    (root / "families/__init__.py").touch()
    (example / "support.py").write_text("""
from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("sample_encoder",),
    tasks=("encoding", "embedding"),
    default_task="encoding",
)
""")
    manifest = {
        "family": "example",
        "task": "embedding",
        "hf_id": MODEL,
        "hf_revision": REVISION,
        "testcases": [{"name": "example-embedding", "input": "private-content"}],
    }
    (manifests / "example-embedding.json").write_text(json.dumps(manifest))

    alternate = root / "families/alternate"
    (alternate / "tests").mkdir(parents=True)
    (alternate / "support.py").write_text("""
from tensorrt_model_connect.model_support import FamilySupport

def describe(metadata):
    if metadata.model_type == "sample_decoder" or "SampleDecoder" in metadata.architectures:
        task = "embedding" if "modules.json" in metadata.files else "text_continuation"
        return FamilySupport(tasks=(task,), default_task=task)
""")
    (alternate / "tests/reference-source.json").write_text(json.dumps(PIN))
    return script


@pytest.fixture
def probe(tmp_path, probe_cli, monkeypatch):
    monkeypatch.delenv("TRTMC_REFERENCE_SOURCE_DIR", raising=False)

    def invoke(model, *args):
        result = subprocess.run(
            [sys.executable, "-I", "-S", str(probe_cli), str(model), *args],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            timeout=30,
            env={**os.environ, "HF_HUB_CACHE": str(tmp_path / "hub")},
        )
        assert result.stderr == ""
        payload = json.loads(result.stdout)
        assert (ROOT / payload["task_guide"]).is_file()
        assert result.returncode == (0 if payload["status"] == "matched" else 2)
        assert "private-content" not in result.stdout
        return payload

    return invoke


def test_local_path_does_not_guess_identity_or_load_weights(tmp_path, probe):
    path = tmp_path / "example-embedding"
    path.mkdir()
    (path / "config.json").write_text('{"model_type":"sample_encoder","name":"private-content"}')
    (path / "model.safetensors").write_text("private-content")
    alias = tmp_path / "my_model"
    alias.symlink_to(path, target_is_directory=True)
    result = probe(alias)
    assert result["path"] == str(path)
    assert result["family"] == "example"
    assert "embedding" in result["tasks"]
    assert result["default_task"] == "encoding"
    assert result["manifests"] == []
    assert "hf_id" not in result
    assert probe(alias, "--revision", "b" * 40)["status"] == "invalid"


def test_probe_flags_extra_reference_source_before_build(tmp_path, probe, monkeypatch):
    (tmp_path / "config.json").write_text('{"model_type":"sample_decoder"}')
    result = probe(tmp_path)
    assert result["reference_source"] == {**PIN, "directory_present": False}
    directory = tmp_path / "local-reference"
    directory.mkdir()
    monkeypatch.setenv("TRTMC_REFERENCE_SOURCE_DIR", str(directory))
    result = probe(tmp_path)
    assert result["reference_source"] == {**PIN, "directory_present": True}


def test_single_pinned_snapshot_without_main(tmp_path, probe):
    path = tmp_path / "hub/models--org--pinned/snapshots" / REVISION
    path.mkdir(parents=True)
    (path / "config.json").write_text('{"model_type":"sample_encoder"}')
    result = probe("org/pinned")
    assert result == probe("org/pinned", "--revision", REVISION)
    assert result["revision"] == REVISION
    assert result["family"] == "example"
    assert result["manifests"] == []
    assert probe("org/pinned", "--revision", "e" * 40)["status"] == "missing"


def test_cached_model_uses_exact_snapshot_and_reports_task_override(tmp_path, probe):
    repo = tmp_path / "hub" / ("models--" + MODEL.replace("/", "--"))
    for revision in (REVISION, "b" * 40):
        directory = repo / "snapshots" / revision
        directory.mkdir(parents=True)
        (directory / "config.json").write_text('{"model_type":"sample_encoder"}')
    assert probe(MODEL)["status"] == "missing"
    (repo / "refs").mkdir()
    (repo / "refs/main").write_text(REVISION)
    result = probe(MODEL)
    assert result == probe(repo / "snapshots" / REVISION)
    assert result["default_task"] == "encoding"
    assert result["manifests"][0]["task"] == "embedding"
    assert result["manifests"][0]["testcases"] == ["example-embedding"]
    assert probe(MODEL, "--revision", "main")["status"] == "invalid"
    assert probe(MODEL, "--revision", "../escape")["status"] == "invalid"
    assert probe(MODEL, "--revision", "b" * 40)["manifests"] == []
    assert probe(MODEL, "--revision", "c" * 40)["status"] == "missing"
    (repo / "refs/main").write_text("../../elsewhere")
    assert probe(MODEL)["status"] == "invalid"
    assert probe(MODEL, "--revision", REVISION) == result


@pytest.mark.parametrize(
    ("config", "status"),
    [
        ("{", "invalid"),
        ('{"model_type":"private-content"}', "unsupported"),
        ('{"model_type":"sample_encoder","architectures":["SampleDecoder"]}', "ambiguous"),
    ],
)
def test_unresolved_input_never_selects_a_family(tmp_path, probe, config, status):
    (tmp_path / "config.json").write_text(config)
    result = probe(tmp_path)
    assert result["status"] == status
    assert "family" not in result
    if status == "ambiguous":
        assert {"example", "alternate"} <= set(result["families"])


def test_missing_and_source_inputs_are_distinct_and_read_only(tmp_path, probe):
    script = tmp_path / "predict.py"
    assert probe(script)["status"] == "missing"
    script.write_text("raise RuntimeError('private-content')")
    assert probe(script)["status"] == "source_only"
    assert probe(tmp_path)["status"] == "source_only"
    assert list(tmp_path.iterdir()) == [script]
    (tmp_path / "AGENTS.md").write_text("private-content")
    assert probe(tmp_path)["status"] == "source_only"


def test_resolution_considers_family_specific_file_presence_without_imports(tmp_path, probe):
    (tmp_path / "config.json").write_text('{"model_type":"sample_decoder"}')
    (tmp_path / "modeling.py").write_text("raise RuntimeError('private-content')")
    assert probe(tmp_path)["default_task"] == "text_continuation"
    (tmp_path / "modules.json").write_text("private-content")
    result = probe(tmp_path)
    assert result["family"] == "alternate"
    assert result["tasks"] == ["embedding"]
    assert result["default_task"] == "embedding"
