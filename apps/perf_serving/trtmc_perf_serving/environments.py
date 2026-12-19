# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference Python environments: a requirements file layered on the serving interpreter.

A model whose native reference needs packages the serving interpreter lacks (remote code, a
family's own dependencies) runs in a virtual environment that sees this interpreter's packages and
adds the requirements on top. Environments are cached by the digest of the requirements, the
interpreter, the install options, and the preparation script with the inputs it declares, so each is created
once per host. Each records its ``pip freeze``
and is reused only while that is unchanged; a changed one is left in place and a fresh one created.
"""

from __future__ import annotations

import hashlib
import itertools
import os
import site
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

PIP_TIMEOUT_S = 7200  # native extensions (for example FlashAttention) build for a long time on aarch64


def _digest(requirements: Path | None, build_isolation: bool, prepare: Path | None = None,
            prepare_inputs: Sequence[Path] = ()) -> str:
    digest = hashlib.sha256(b"trtmc-perf-serve-reference-env-v1\0")
    digest.update(requirements.read_bytes() if requirements is not None else b"")
    if prepare is not None:
        digest.update(b"\0prepare\0" + prepare.read_bytes())
    for root in prepare_inputs:  # what the script reads besides itself, by path below the input's parent
        files = sorted(path for path in root.rglob("*") if path.is_file() and "__pycache__" not in path.parts) \
            if root.is_dir() else [root]
        for path in files:
            digest.update(b"\0input\0" + str(path.relative_to(root.parent)).encode() + b"\0"
                          + hashlib.sha256(path.read_bytes()).digest())
    digest.update(f"{sys.executable}\0{sys.version}\0build-isolation={build_isolation}".encode())
    return digest.hexdigest()


def _inherit_site_packages(environment: Path) -> None:
    """Make the serving interpreter's packages visible: ``--system-site-packages`` of a venv created
    from another venv only reaches the base interpreter."""
    children = sorted(environment.glob("lib/python*/site-packages"))
    if len(children) != 1:
        raise RuntimeError(f"no unambiguous site-packages directory in {environment}")
    parents = sorted({str(Path(value).resolve()) for value in site.getsitepackages() if Path(value).is_dir()})
    (children[0] / "trtmc-serving-environment.pth").write_text("\n".join(parents) + "\n")


def _run(command: list[str], log: Path, timeout: int) -> None:
    env = {**os.environ, "MAX_JOBS": os.environ.get("MAX_JOBS", "4")}  # bounded extension builds
    with open(log, "a") as handle:
        handle.write(f"+ {' '.join(command)}\n")
        handle.flush()
        try:
            code = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"{' '.join(command[:4])} timed out after {timeout}s; see {log}") from error
        except OSError as error:
            raise RuntimeError(f"{' '.join(command[:4])} failed to start ({error}); see {log}") from error
    if code != 0:
        raise RuntimeError(f"{' '.join(command[:4])} failed (exit {code}); see {log}")


def reference_python(requirements: Path | None, root: Path, *, build_isolation: bool = True,
                     prepare: Path | None = None, prepare_inputs: Sequence[Path] = ()) -> Path:
    """The interpreter of the environment for ``requirements`` (created on first use); ``prepare`` runs once
    after the install, in the environment's directory (for example an upstream checkout). Without requirements
    the environment only holds what ``prepare`` writes (for example a prepared checkpoint). ``prepare_inputs``
    are the files and directories the script reads besides itself: a change to any of them prepares a fresh
    environment, as a change to the script does."""
    if requirements is None and prepare is None:
        raise RuntimeError("a reference environment needs requirements or a preparation script")
    if prepare_inputs and prepare is None:
        raise RuntimeError("preparation inputs need a preparation script")
    prepare_inputs = [path.resolve() for path in prepare_inputs]
    for path in prepare_inputs:
        if not path.exists():
            raise RuntimeError(f"preparation input not found: {path}")
    if requirements is not None:
        requirements = requirements.resolve()
        if not requirements.is_file():
            raise RuntimeError(f"requirements file not found: {requirements}")
    if prepare is not None and not prepare.resolve().is_file():
        raise RuntimeError(f"preparation script not found: {prepare}")
    expected = _digest(requirements, build_isolation, prepare.resolve() if prepare else None, prepare_inputs)
    if requirements is None:
        name = prepare.stem
    else:
        name = requirements.parent.name if requirements.name == "requirements.txt" else requirements.stem
    for attempt in itertools.count():
        environment = root.resolve() / (f"{name}-{expected[:12]}" + (f"-r{attempt}" if attempt else ""))
        python, stamp, frozen = environment / "bin/python", environment / ".requirements.sha256", environment / ".freeze"
        if not environment.exists():
            break  # created here
        if python.is_file() and stamp.is_file() and stamp.read_text().strip() == expected and frozen.is_file():
            try:
                if not _broken_symlinks(environment / "trtmc-reference") and _freeze(python) == frozen.read_text():
                    return python
            except (OSError, subprocess.SubprocessError):  # a broken interpreter: replaced like a changed one
                pass
        # Unfinished, changed since its creation, or without its freeze record: left as it is, and the next
        # directory is created afresh.
    environment.parent.mkdir(parents=True, exist_ok=True)
    log = environment.parent / f"{environment.name}.setup.log"
    def _run_phase(command: list[str], timeout: int, phase: str) -> None:
        try:
            _run(command, log, timeout)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"[{phase}] {' '.join(command[:4])} timed out after {timeout}s; see {log}") from error
        except OSError as error:
            raise RuntimeError(f"[{phase}] {' '.join(command[:4])} failed to start ({error}); see {log}") from error
        except RuntimeError as error:
            if f"[{phase}]" in str(error):
                raise
            raise RuntimeError(f"[{phase}] {error}") from error

    _run_phase([sys.executable, "-m", "venv", "--system-site-packages", str(environment)], 600, "ref_env_install")
    _inherit_site_packages(environment)
    install = [str(python), "-m", "pip", "install", "--disable-pip-version-check"]
    if requirements is not None and not build_isolation:
        install.append("--no-build-isolation")
        # A non-isolated source build imports its build backend from this environment, so it must be there
        # first (copies inherited from the serving interpreter already satisfy this).
        _run_phase([*install, "setuptools", "wheel"], PIP_TIMEOUT_S, "ref_env_install")
    if requirements is not None:
        _run_phase([*install, "-r", str(requirements)], PIP_TIMEOUT_S, "ref_env_install")
    if prepare is not None:
        _run_phase([str(python), str(prepare.resolve()), str(environment)], PIP_TIMEOUT_S, "reference_prepare")
    frozen.write_text(_freeze(python))
    stamp.write_text(expected + "\n")
    return python


def _broken_symlinks(root: Path) -> list[Path]:
    """Return any dangling symlinks under a prepared reference asset tree (e.g. after external cache eviction)."""
    if root.is_symlink() and not root.exists():
        return [root]
    if not root.is_dir():
        return []
    broken: list[Path] = []
    for current, dirs, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        for name in (*dirs, *files):
            candidate = current_path / name
            if candidate.is_symlink() and not candidate.exists():
                broken.append(candidate)
    return broken


def _freeze(python: Path) -> str:
    """The environment's resolved packages (``pip freeze --all``), recorded at creation, verified at reuse."""
    return subprocess.run([str(python), "-m", "pip", "freeze", "--all"], capture_output=True, text=True,
                          check=True, timeout=300).stdout
