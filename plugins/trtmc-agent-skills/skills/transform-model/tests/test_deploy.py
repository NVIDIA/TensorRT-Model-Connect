# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the deployment helper with CPU-only CMake and inspect fixtures."""

import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[5]
HELPER = ROOT / "plugins/trtmc-agent-skills/skills/transform-model/helpers/deploy.py"
INFO = {
    "format": 1,
    "family": "example",
    "task": "embedding",
    "backend": "trt",
    "provenance": {"build": {"tensor_parallel_size": 1, "context_parallel_size": 1}},
    "sections": {"weights": {"offset": 0, "length": 1}},
}


@pytest.fixture
def stage(tmp_path):
    (tmp_path / "core").symlink_to(ROOT / "core", target_is_directory=True)
    (tmp_path / "families/example").mkdir(parents=True)
    (tmp_path / "families/__init__.py").touch()
    cmake = tmp_path / "cmake"
    cmake.write_text("""#!/usr/bin/env python3
import json, shutil, sys
from pathlib import Path

with open("commands", "a") as log:
    print(json.dumps(sys.argv[1:]), file=log)
print("CMake progress")
if sys.argv[1] == "--build":
    dest = Path(sys.argv[2])
    for target in sys.argv[sys.argv.index("--target") + 1:]:
        if target == "trtmc":
            shutil.copy("inspect", dest / target)
            for library in ("libtrtmc_core.so", "libtrtmc_runtime.so", "libtrtmc_c.so.1"):
                (dest / library).touch()
            shutil.copytree("families", dest / "families")
        else:
            (dest / ("lib" + target + ".so")).touch()
            replacement = Path("replacement")
            if replacement.exists():
                replacement.replace("my model.bundle")
            if Path("plugin").exists():
                (dest / "libextra.so").touch()
""")
    cmake.chmod(0o700)
    inspect = tmp_path / "inspect"
    inspect.write_text("""#!/usr/bin/env python3
import json, sys
from pathlib import Path

assert sys.argv[1] == "inspect"
info = json.loads(Path(sys.argv[2]).read_text())
if Path.cwd().name != "native" and info["task"] == "mismatch":
    info["task"] = "other"
print(json.dumps(info))
""")
    inspect.chmod(0o700)
    bundle = tmp_path / "my model.bundle"
    bundle.write_text(json.dumps(INFO))

    def invoke():
        return subprocess.run(
            [sys.executable, "-I", "-S", HELPER, bundle.name, "--out", "run", "--sm", "103"],
            cwd=tmp_path,
            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
            text=True,
            capture_output=True,
            timeout=15,
        )

    return invoke


@pytest.mark.parametrize("native", [False, True])
def test_stages_only_selected_native_commands(tmp_path, stage, native):
    commands = [{"executor": "python", "name": "build", "handler": "cli:build", "arguments": []}]
    if native:
        commands.append({"executor": "native", "name": "run", "handler": "run", "arguments": []})
    descriptor = "families/example/cli.json"
    (tmp_path / descriptor).write_text(json.dumps({"version": 1, "commands": commands}))
    result = stage()
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["status"] == "staged" and receipt["inference"] == "not_run"
    assert Path(receipt["bundle"]).read_bytes() == (tmp_path / "my model.bundle").read_bytes()
    first, core, second, selected = [
        json.loads(line) for line in (tmp_path / "commands").read_text().splitlines()
    ]
    assert "-DTRTMC_BUILD_FAMILIES=" in first
    assert "-DCMAKE_CUDA_ARCHITECTURES=103-real" in first
    assert core[core.index("--target") + 1 :] == ["trtmc"]
    assert "-DTRTMC_BUILD_FAMILIES=example" in second
    targets = ["trtmc_backend_trt", "trtmc_model_example"]
    if native:
        targets.append("trtmc_cli_example")
    assert selected[selected.index("--target") + 1 :] == targets
    expected = {
        "my model.bundle",
        "trtmc",
        "libtrtmc_core.so",
        "libtrtmc_runtime.so",
        "libtrtmc_c.so.1",
    }
    expected.update(f"lib{target}.so" for target in targets)
    if native:
        expected.add(descriptor)
    root = tmp_path / "run/deploy"
    assert set(receipt["files"]) == expected
    assert {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} == expected


@pytest.mark.parametrize("existing", ["native", "deploy"])
def test_refuses_existing_output(tmp_path, stage, existing):
    (tmp_path / "run" / existing).mkdir(parents=True)
    assert stage().returncode != 0
    assert not (tmp_path / "commands").exists()


def test_does_not_publish_a_failed_staged_inspection(tmp_path, stage):
    (tmp_path / "my model.bundle").write_text(json.dumps({**INFO, "task": "mismatch"}))
    result = stage()
    assert result.returncode != 0 and result.stdout == ""
    assert "metadata differs" in result.stderr
    assert not (tmp_path / "run/deploy").exists()


def test_stages_inspected_bytes_when_source_path_is_replaced(tmp_path, stage):
    original = tmp_path / "my model.bundle"
    before = original.read_bytes()
    # Different bytes with an identical inspect result.
    (tmp_path / "replacement").write_text(json.dumps(INFO, indent=2))
    result = stage()
    assert result.returncode == 0, result.stderr
    assert original.read_bytes() != before
    assert json.loads(original.read_bytes()) == INFO
    assert Path(json.loads(result.stdout)["bundle"]).read_bytes() == before


def test_missing_provenance_blocks_staging(tmp_path, stage):
    (tmp_path / "my model.bundle").write_text(json.dumps({**INFO, "provenance": None}))
    result = stage()
    assert result.returncode != 0 and "Cannot verify" in result.stderr
    assert not (tmp_path / "run/deploy").exists()
    assert len((tmp_path / "commands").read_text().splitlines()) == 2


def test_extra_dependencies_are_not_silently_dropped(tmp_path, stage):
    (tmp_path / "plugin").touch()
    result = stage()
    assert result.returncode != 0 and "libextra.so" in result.stderr
    assert not (tmp_path / "run/deploy").exists()


def test_default_uses_current_cuda_device(tmp_path, monkeypatch):
    deploy = runpy.run_path(str(HELPER))["deploy"]
    monkeypatch.setitem(deploy.__globals__, "detect_local_platform", lambda: {"sm": 90})
    build = Mock(side_effect=RuntimeError("stop before CMake"))
    monkeypatch.setitem(deploy.__globals__, "_build", build)
    bundle = tmp_path / "model.bundle"
    bundle.touch()
    with pytest.raises(RuntimeError, match="stop before CMake"):
        deploy(bundle, tmp_path)
    build.assert_called_once_with(tmp_path / "native", 90, "", ["trtmc"])


@pytest.mark.parametrize(
    "invalid",
    [
        {"family": "../outside"},
        {"family": "example;other"},
        {"task": "bad-id"},
        {"backend": "trt_rtx"},
        {"sections": {}},
        {"provenance": {"build": "unrecognized"}},
        {"provenance": {}},
        {"provenance": {"build": {"tensor_parallel_size": 1}}},
        {"provenance": {"build": {"context_parallel_size": 1}}},
        {"provenance": {"build": {"tensor_parallel_size": True, "context_parallel_size": 1}}},
        {"provenance": {"build": {"tensor_parallel_size": 2, "context_parallel_size": 1}}},
        {"provenance": {"build": {"context_parallel_size": 4, "tensor_parallel_size": 1}}},
    ],
)
def test_rejects_unsupported_bundles_before_family_build(invalid):
    with pytest.raises(ValueError):
        runpy.run_path(str(HELPER))["_targets"]({**INFO, **invalid})
