# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the agent's discovery command without Hub or TensorRT packages."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[5]
PROBE = Path(__file__).resolve().parents[1] / "helpers/probe.py"


def probe(tmp_path, model, *args):
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(PROBE), str(model), *args],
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


def test_local_path_does_not_guess_identity_or_load_weights(tmp_path):
    path = tmp_path / "all-MiniLM-L6-v2"
    path.mkdir()
    (path / "config.json").write_text('{"model_type":"bert","name":"private-content"}')
    (path / "model.safetensors").write_text("private-content")
    alias = tmp_path / "my_model"
    alias.symlink_to(path, target_is_directory=True)
    result = probe(tmp_path, alias)
    assert result["path"] == str(path)
    assert result["family"] == "bert"
    assert "embedding" in result["tasks"]
    assert result["default_task"] == "encoding"
    assert result["manifests"] == []
    assert "hf_id" not in result
    assert probe(tmp_path, alias, "--revision", "b" * 40)["status"] == "invalid"


def test_probe_flags_extra_reference_source_before_build(tmp_path, monkeypatch):
    monkeypatch.delenv("TRTMC_REFERENCE_SOURCE_DIR", raising=False)
    (tmp_path / "config.json").write_text('{"model_type":"patchtsmixer"}')
    pin = json.loads((ROOT / "families/patchtsmixer/tests/reference-source.json").read_text())
    result = probe(tmp_path, tmp_path)
    assert result["reference_source"] == {**pin, "directory_present": False}
    directory = tmp_path / "local-reference"
    directory.mkdir()
    monkeypatch.setenv("TRTMC_REFERENCE_SOURCE_DIR", str(directory))
    result = probe(tmp_path, tmp_path)
    assert result["reference_source"] == {**pin, "directory_present": True}


def test_single_pinned_snapshot_without_main(tmp_path):
    sha = "d" * 40
    path = tmp_path / "hub/models--org--pinned/snapshots" / sha
    path.mkdir(parents=True)
    (path / "config.json").write_text('{"model_type":"bert"}')
    result = probe(tmp_path, "org/pinned")
    assert result == probe(tmp_path, "org/pinned", "--revision", sha)
    assert result["revision"] == sha
    assert result["family"] == "bert"
    assert probe(tmp_path, "org/pinned", "--revision", "e" * 40)["status"] == "missing"


def test_cached_model_uses_exact_snapshot_and_reports_task_override(tmp_path):
    manifest = json.loads(
        (ROOT / "families/bert/tests/manifests/all-minilm-l6-v2.json").read_text()
    )
    model, sha = manifest["hf_id"], manifest["hf_revision"]
    repo = tmp_path / "hub" / ("models--" + model.replace("/", "--"))
    for revision in (sha, "b" * 40):
        directory = repo / "snapshots" / revision
        directory.mkdir(parents=True)
        (directory / "config.json").write_text('{"model_type":"bert"}')
    assert probe(tmp_path, model)["status"] == "missing"
    (repo / "refs").mkdir()
    (repo / "refs/main").write_text(sha)
    result = probe(tmp_path, model)
    assert result == probe(tmp_path, repo / "snapshots" / sha)
    assert result["default_task"] == "encoding"
    assert result["manifests"][0]["task"] == "embedding"
    assert result["manifests"][0]["testcases"] == ["all-minilm-l6-v2"]
    assert probe(tmp_path, model, "--revision", "main")["status"] == "invalid"
    assert probe(tmp_path, model, "--revision", "../escape")["status"] == "invalid"
    assert probe(tmp_path, model, "--revision", "b" * 40)["manifests"] == []
    assert probe(tmp_path, model, "--revision", "c" * 40)["status"] == "missing"
    (repo / "refs/main").write_text("../../elsewhere")
    assert probe(tmp_path, model)["status"] == "invalid"
    assert probe(tmp_path, model, "--revision", sha) == result


@pytest.mark.parametrize(
    ("config", "status"),
    [
        ("{", "invalid"),
        ('{"model_type":"private-content"}', "unsupported"),
        ('{"model_type":"bert","architectures":["DetrForObjectDetection"]}', "ambiguous"),
    ],
)
def test_unresolved_input_never_selects_a_family(tmp_path, config, status):
    (tmp_path / "config.json").write_text(config)
    result = probe(tmp_path, tmp_path)
    assert result["status"] == status
    assert "family" not in result
    if status == "ambiguous":
        assert {"bert", "detr"} <= set(result["families"])


def test_missing_and_source_inputs_are_distinct_and_read_only(tmp_path):
    script = tmp_path / "predict.py"
    assert probe(tmp_path, script)["status"] == "missing"
    script.write_text("raise RuntimeError('private-content')")
    assert probe(tmp_path, script)["status"] == "source_only"
    assert probe(tmp_path, tmp_path)["status"] == "source_only"
    assert list(tmp_path.iterdir()) == [script]
    (tmp_path / "AGENTS.md").write_text("private-content")
    assert probe(tmp_path, tmp_path)["status"] == "source_only"


def test_resolution_considers_family_specific_file_presence_without_imports(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type":"qwen3"}')
    (tmp_path / "modeling.py").write_text("raise RuntimeError('private-content')")
    assert probe(tmp_path, tmp_path)["default_task"] == "text_continuation"
    (tmp_path / "modules.json").write_text("private-content")
    result = probe(tmp_path, tmp_path)
    assert result["family"] == "qwen"
    assert result["tasks"] == ["embedding"]
    assert result["default_task"] == "embedding"
