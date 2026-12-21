# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path

import pytest

from trtmc_perf_serving import cli, environments


def test_reference_env_without_requirements_is_the_serving_interpreter(capsys, tmp_path):
    assert cli.main(["reference-env", "--root", str(tmp_path)]) == 0
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert printed == {"python": sys.executable, "requirements": None}


def test_environments_are_keyed_by_requirements_and_reused(tmp_path, monkeypatch):
    requirements = tmp_path / "fam" / "requirements.txt"
    requirements.parent.mkdir()
    requirements.write_text("# nothing to install\n")
    commands = []

    def run(command, log, timeout):
        commands.append(command[:4])
        if command[1:3] == ["-m", "venv"]:
            environment = Path(command[-1])
            (environment / "bin").mkdir(parents=True)
            (environment / "bin/python").write_text("")
            (environment / "lib/python3/site-packages").mkdir(parents=True)

    monkeypatch.setattr(environments, "_run", run)
    monkeypatch.setattr(environments, "_freeze", lambda python: "numpy==1\n")
    first = environments.reference_python(requirements, tmp_path / "envs")
    assert first.parent.parent.name.startswith("fam-") and (first.parent.parent / ".requirements.sha256").is_file()
    pth = first.parent.parent / "lib/python3/site-packages/trtmc-serving-environment.pth"
    assert pth.is_file() and pth.read_text().strip()  # the serving interpreter's packages stay visible
    assert environments.reference_python(requirements, tmp_path / "envs") == first and len(commands) == 2  # reused
    requirements.write_text("numpy\n")
    assert environments.reference_python(requirements, tmp_path / "envs") != first  # new requirements, new environment
    with pytest.raises(RuntimeError, match="not found"):
        environments.reference_python(tmp_path / "missing.txt", tmp_path / "envs")
    current = environments.reference_python(requirements, tmp_path / "envs")
    monkeypatch.setattr(environments, "_freeze", lambda python: "numpy==2\n")  # changed under us: a fresh one
    fresh = environments.reference_python(requirements, tmp_path / "envs")
    assert fresh != current and fresh.parent.parent.name.endswith("-r1") and current.is_file()  # the old one is kept
    assert environments.reference_python(requirements, tmp_path / "envs") == fresh  # and the fresh one reused
    (fresh.parent.parent / ".freeze").unlink()  # no freeze record: not trusted either
    assert environments.reference_python(requirements, tmp_path / "envs").parent.parent.name.endswith("-r2")
    other = tmp_path / "other" / "requirements.txt"
    other.parent.mkdir()
    other.write_text("# a directory left by an unfinished creation\n")
    stale = tmp_path / "envs" / f"other-{environments._digest(other.resolve(), True)[:12]}"
    (stale / "keep.txt").parent.mkdir(parents=True)
    (stale / "keep.txt").write_text("x")
    created = environments.reference_python(other, tmp_path / "envs")
    assert created.parent.parent.name.endswith("-r1") and (stale / "keep.txt").read_text() == "x"  # never overlaid


def test_a_preparation_script_alone_gets_an_environment_without_installs(tmp_path, monkeypatch):
    prepare = tmp_path / "fam" / "prepare_checkpoint.py"
    prepare.parent.mkdir()
    prepare.write_text("pass\n")
    commands = []

    def run(command, log, timeout):
        commands.append(command)
        if command[1:3] == ["-m", "venv"]:
            environment = Path(command[-1])
            (environment / "bin").mkdir(parents=True)
            (environment / "bin/python").write_text("")
            (environment / "lib/python3/site-packages").mkdir(parents=True)

    monkeypatch.setattr(environments, "_run", run)
    monkeypatch.setattr(environments, "_freeze", lambda python: "numpy==1\n")
    python = environments.reference_python(None, tmp_path / "envs", prepare=prepare)
    environment = python.parent.parent
    assert environment.name.startswith("prepare_checkpoint-")
    assert not any(command[1:4] == ["-m", "pip", "install"] for command in commands)  # nothing to install
    assert commands[-1] == [str(python), str(prepare.resolve()), str(environment)]
    assert environments.reference_python(None, tmp_path / "envs", prepare=prepare) == python  # reused
    with pytest.raises(RuntimeError, match="requirements or a preparation script"):
        environments.reference_python(None, tmp_path / "envs")


def test_a_change_to_a_preparation_input_prepares_a_fresh_environment(tmp_path, monkeypatch):
    family = tmp_path / "fam"
    (family / "scales").mkdir(parents=True)
    prepare, quantizer, scales = family / "prepare_checkpoint.py", family / "quantization.py", family / "scales"
    prepare.write_text("pass\n")
    quantizer.write_text("BLOCK = 128\n")
    (scales / "m.npz").write_bytes(b"\x00\x01")
    prepared = []

    def run(command, log, timeout):
        if command[1:3] == ["-m", "venv"]:
            environment = Path(command[-1])
            (environment / "bin").mkdir(parents=True)
            (environment / "bin/python").write_text("")
            (environment / "lib/python3/site-packages").mkdir(parents=True)
        elif command[1] == str(prepare.resolve()):
            prepared.append(Path(command[2]))

    monkeypatch.setattr(environments, "_run", run)
    monkeypatch.setattr(environments, "_freeze", lambda python: "numpy==1\n")

    def environment():
        return environments.reference_python(None, tmp_path / "envs", prepare=prepare,
                                             prepare_inputs=[quantizer, scales])

    first = environment()
    assert environment() == first and len(prepared) == 1  # unchanged inputs: reused, not prepared again
    (scales / "m.npz").write_bytes(b"\x00\x02")  # new scales
    second = environment()
    (scales / "other.npz").write_bytes(b"\x03")  # a new file in an input directory
    third = environment()
    quantizer.write_text("BLOCK = 64\n")  # a changed input file
    fourth = environment()
    assert len({first, second, third, fourth}) == 4 and len(prepared) == 4
    assert environments.reference_python(None, tmp_path / "envs", prepare=prepare) not in {first, second, third, fourth}
    with pytest.raises(RuntimeError, match="preparation input not found"):
        environments.reference_python(None, tmp_path / "envs", prepare=prepare, prepare_inputs=[family / "missing"])
    with pytest.raises(RuntimeError, match="need a preparation script"):
        environments.reference_python(family / "requirements.txt", tmp_path / "envs", prepare_inputs=[quantizer])


def test_a_non_isolated_install_provides_the_build_backend_first(tmp_path, monkeypatch):
    requirements = tmp_path / "fam" / "requirements.txt"
    requirements.parent.mkdir()
    requirements.write_text("flash-attn\n")
    commands = []

    def run(command, log, timeout):
        commands.append(command)
        if command[1:3] == ["-m", "venv"]:
            environment = Path(command[-1])
            (environment / "bin").mkdir(parents=True)
            (environment / "bin/python").write_text("")
            (environment / "lib/python3/site-packages").mkdir(parents=True)

    monkeypatch.setattr(environments, "_run", run)
    monkeypatch.setattr(environments, "_freeze", lambda python: "torch==2\n")
    environments.reference_python(requirements, tmp_path / "envs", build_isolation=False)
    pip = [command for command in commands if command[1:4] == ["-m", "pip", "install"]]
    assert [command[-2:] for command in pip] == [["setuptools", "wheel"], ["-r", str(requirements.resolve())]]
    assert all("--no-build-isolation" in command for command in pip)

    commands.clear()
    environments.reference_python(requirements, tmp_path / "isolated", build_isolation=True)
    pip = [command for command in commands if command[1:4] == ["-m", "pip", "install"]]
    assert [command[-2:] for command in pip] == [["-r", str(requirements.resolve())]]
    assert "--no-build-isolation" not in pip[0]  # an isolated install keeps pip's build isolation


def test_the_serving_cli_has_no_script_backend():
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "--profile", "p", "--backend", "script", "--records", "r", "--scratch", "s"])


def test_family_native_files_import_nothing_from_the_applications():
    """A family must not depend on a consumer of its API (AGENTS.md): its native pipeline gets the serving
    mechanics as ``host`` instead of importing them."""
    import ast

    root = Path(__file__).resolve().parents[3]
    files = sorted(root.glob("families/*/reference/*.py"))
    assert files
    for file in files:
        for node in ast.walk(ast.parse(file.read_text())):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert not [name for name in names if name.split(".")[0].startswith(("trtmc_perf_serving",
                                                                                 "trtmc_aiperf"))], file


def test_family_adapters_load_from_their_file(tmp_path):
    from trtmc_perf_serving.backends.reference import ReferenceBackend
    from trtmc_perf_serving.backends.reference.common import ReferenceSpec

    adapter = tmp_path / "fam" / "reference" / "adapter.py"
    adapter.parent.mkdir(parents=True)
    adapter.write_text("class Adapter:\n    def __init__(self, spec, host):\n        self.spec, self.host = spec, host\n")
    backend = ReferenceBackend(ReferenceSpec(operation="world_model", model="m", adapter=str(adapter)))
    assert backend.describe()["adapter"] == "Adapter"
    host = backend._adapter.host  # the backend's mechanics, handed to the family file
    assert issubclass(host.Error, RuntimeError) and host.required({"a": 1}, "a") == 1
    assert host.invocation({"x": 1}, 2.0).model_call_ms == 2.0
    with pytest.raises(Exception, match="not found"):
        ReferenceBackend(ReferenceSpec(operation="world_model", model="m", adapter=str(tmp_path / "missing.py")))


def test_prepared_environment_with_broken_symlink_is_not_reused_and_rebuilds_cleanly(tmp_path, monkeypatch):
    """Regression test for cancel -> HF cache cleanup -> resume: a cached reference environment whose
    trtmc-reference/ symlinks point to deleted cache blobs must never be silently reused."""
    prepare = tmp_path / "fam" / "prepare_overlay.py"
    prepare.parent.mkdir()
    prepare.write_text("pass\n")
    hub_blob = tmp_path / "hf-cache" / "models--org--demo" / "blobs" / "sha1"
    hub_blob.parent.mkdir(parents=True)
    hub_blob.write_bytes(b"weights")
    prepared_dirs: list[Path] = []

    def run(command, log, timeout):
        if command[1:3] == ["-m", "venv"]:
            environment = Path(command[-1])
            (environment / "bin").mkdir(parents=True)
            (environment / "bin/python").write_text("")
            (environment / "lib/python3/site-packages").mkdir(parents=True)
        elif command[1] == str(prepare.resolve()):
            env_dir = Path(command[2])
            overlay = env_dir / "trtmc-reference" / "model-overlay"
            overlay.mkdir(parents=True, exist_ok=True)
            if not hub_blob.exists():
                hub_blob.parent.mkdir(parents=True, exist_ok=True)
                hub_blob.write_bytes(b"restored-weights")
            (overlay / "weights.safetensors").symlink_to(hub_blob)
            prepared_dirs.append(env_dir)

    monkeypatch.setattr(environments, "_run", run)
    monkeypatch.setattr(environments, "_freeze", lambda python: "numpy==1\n")

    first = environments.reference_python(None, tmp_path / "envs", prepare=prepare)
    assert environments.reference_python(None, tmp_path / "envs", prepare=prepare) == first
    assert len(prepared_dirs) == 1

    # Simulate external cache cleanup breaking the symlink inside trtmc-reference/.
    hub_blob.unlink()
    assert environments._broken_symlinks(first.parent.parent / "trtmc-reference")

    rebuilt = environments.reference_python(None, tmp_path / "envs", prepare=prepare)
    assert rebuilt != first
    assert rebuilt.parent.parent.name.endswith("-r1")
    assert len(prepared_dirs) == 2
    assert not environments._broken_symlinks(rebuilt.parent.parent / "trtmc-reference")
    assert (rebuilt.parent.parent / "trtmc-reference/model-overlay/weights.safetensors").read_bytes() == b"restored-weights"


def test_pr_t2_sol_r9_p2_9_malformed_prepared_manifest_rejects_reuse(tmp_path, monkeypatch):
    """PR-T2 Sol R9 P2-9: A malformed .trtmc-prepared-files.json (non-list JSON, null/empty/escape entries,
    or symlinked manifest) must reject cached environment reuse and force a clean rebuild."""
    prepare = tmp_path / "fam" / "prepare_overlay.py"
    prepare.parent.mkdir()
    prepare.write_text("pass\n")
    built: list[Path] = []

    def run(command, log, timeout):
        if command[1:3] == ["-m", "venv"]:
            environment = Path(command[-1])
            (environment / "bin").mkdir(parents=True)
            (environment / "bin/python").write_text("")
            (environment / "lib/python3/site-packages").mkdir(parents=True)
        elif command[1] == str(prepare.resolve()):
            env_dir = Path(command[2])
            overlay = env_dir / "trtmc-reference" / "model-overlay"
            overlay.mkdir(parents=True, exist_ok=True)
            (overlay / "weights.bin").write_bytes(b"ok")
            built.append(env_dir)

    monkeypatch.setattr(environments, "_run", run)
    monkeypatch.setattr(environments, "_freeze", lambda python: "numpy==1\n")

    first = environments.reference_python(None, tmp_path / "envs", prepare=prepare)
    env_dir = first.parent.parent
    manifest = env_dir / environments.PREPARED_FILES_MANIFEST
    assert manifest.is_file()

    for bad_payload in ("{}", "[null]", '[""]', '["../escape"]'):
        manifest.write_text(bad_payload, encoding="utf-8")
        assert environments._missing_prepared_paths(env_dir) == [environments.PREPARED_FILES_MANIFEST]
        assert environments.find_cached_reference_python(None, tmp_path / "envs", prepare=prepare) is None

    # Normal setup must rebuild rather than reusing the environment with malformed manifest.
    rebuilt = environments.reference_python(None, tmp_path / "envs", prepare=prepare)
    assert rebuilt != first and len(built) == 2
