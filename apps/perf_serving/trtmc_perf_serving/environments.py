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

from contextlib import contextmanager
import fcntl
import hashlib
import inspect
import itertools
import json
import os
import site
import stat
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path

PIP_TIMEOUT_S = 7200  # native extensions (for example FlashAttention) build for a long time on aarch64
PREPARED_FILES_MANIFEST = ".prepared-files.json"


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


def _run(command: list[str], log: Path, timeout: int, *, extra_env: dict[str, str] | None = None) -> None:
    env = {**os.environ, "MAX_JOBS": os.environ.get("MAX_JOBS", "4")}  # bounded extension builds
    if extra_env:
        env.update(extra_env)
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


def _resolve_env_inputs(
    requirements: Path | None,
    build_isolation: bool,
    prepare: Path | None = None,
    prepare_inputs: Sequence[Path] = (),
) -> tuple[Path | None, Path | None, list[Path], str, str]:
    if requirements is None and prepare is None:
        raise RuntimeError("a reference environment needs requirements or a preparation script")
    if prepare_inputs and prepare is None:
        raise RuntimeError("preparation inputs need a preparation script")
    resolved_inputs = [path.resolve() for path in prepare_inputs]
    for path in resolved_inputs:
        if not path.exists():
            raise RuntimeError(f"preparation input not found: {path}")
    resolved_req = requirements.resolve() if requirements is not None else None
    if resolved_req is not None and not resolved_req.is_file():
        raise RuntimeError(f"requirements file not found: {resolved_req}")
    resolved_prep = prepare.resolve() if prepare is not None else None
    if resolved_prep is not None and not resolved_prep.is_file():
        raise RuntimeError(f"preparation script not found: {prepare}")
    expected = _digest(resolved_req, build_isolation, resolved_prep, resolved_inputs)
    if resolved_req is None:
        name = resolved_prep.stem
    else:
        name = resolved_req.parent.name if resolved_req.name == "requirements.txt" else resolved_req.stem
    return resolved_req, resolved_prep, resolved_inputs, expected, name


def _is_valid_cached_env(
    environment: Path,
    expected: str,
    *,
    required_paths: Sequence[str] = (),
) -> Path | None:
    python, stamp, frozen = environment / "bin/python", environment / ".requirements.sha256", environment / ".freeze"
    if not (python.is_file() and stamp.is_file() and stamp.read_text().strip() == expected and frozen.is_file()):
        return None
    try:
        if (
            not _broken_symlinks(environment / "trtmc-reference")
            and not _missing_prepared_paths(environment, required_paths)
            and _freeze(python) == frozen.read_text()
        ):
            return python
    except (OSError, subprocess.SubprocessError):  # a broken interpreter: replaced like a changed one
        return None
    return None


def find_cached_reference_python(
    requirements: Path | None,
    root: Path,
    *,
    build_isolation: bool = True,
    prepare: Path | None = None,
    prepare_inputs: Sequence[Path] = (),
    required_paths: Sequence[str] = (),
) -> Path | None:
    """Return an existing validated cached reference interpreter without creating or modifying anything."""
    _, _, _, expected, name = _resolve_env_inputs(requirements, build_isolation, prepare, prepare_inputs)
    resolved_root = root.resolve()
    if not resolved_root.is_dir():
        return None
    for attempt in itertools.count():
        environment = resolved_root / (f"{name}-{expected[:12]}" + (f"-r{attempt}" if attempt else ""))
        if not environment.exists() and not environment.is_symlink():
            return None
        with _shared_root_lock(resolved_root):
            found = _is_valid_cached_env(environment, expected, required_paths=required_paths)
        if found is not None:
            return found


def reference_python(requirements: Path | None, root: Path, *, build_isolation: bool = True,
                     prepare: Path | None = None, prepare_inputs: Sequence[Path] = (),
                     required_paths: Sequence[str] = ()) -> Path:
    """The interpreter of the environment for ``requirements`` (created on first use); ``prepare`` runs once
    after the install, in the environment's directory (for example an upstream checkout). Without requirements
    the environment only holds what ``prepare`` writes (for example a prepared checkpoint). ``prepare_inputs``
    are the files and directories the script reads besides itself: a change to any of them prepares a fresh
    environment, as a change to the script does."""
    requirements, prepare, prepare_inputs, expected, name = _resolve_env_inputs(
        requirements, build_isolation, prepare, prepare_inputs
    )
    resolved_root = root.resolve()
    for attempt in itertools.count():
        environment = resolved_root / (f"{name}-{expected[:12]}" + (f"-r{attempt}" if attempt else ""))
        python, stamp, frozen = environment / "bin/python", environment / ".requirements.sha256", environment / ".freeze"
        if not environment.exists() and not environment.is_symlink():
            break  # created here
        with _shared_root_lock(resolved_root):
            found = _is_valid_cached_env(environment, expected, required_paths=required_paths)
        if found is not None:
            return found
        # Unfinished, changed since its creation, missing prepared assets, or without its freeze record:
        # left as it is, and the next directory is created afresh.
    environment.parent.mkdir(parents=True, exist_ok=True)
    log = environment.parent / f"{environment.name}.setup.log"
    def _run_phase(
        command: list[str], timeout: int, phase: str, *, extra_env: dict[str, str] | None = None
    ) -> None:
        try:
            if extra_env is not None and "extra_env" in inspect.signature(_run).parameters:
                _run(command, log, timeout, extra_env=extra_env)
            else:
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
        with _shared_root_lock(resolved_root) as coord_locked:
            prep_env = {"TRTMCREF_COORD_LOCK_HELD": str(os.getpid())} if coord_locked else None
            _run_phase([str(python), str(prepare), str(environment)], PIP_TIMEOUT_S, "reference_prepare",
                       extra_env=prep_env)
            prepared = _snapshot_prepared_files(environment)
            if prepared:
                (environment / PREPARED_FILES_MANIFEST).write_text(json.dumps(prepared, indent=2) + "\n")
            missing = _missing_prepared_paths(environment, required_paths)
    else:
        with _shared_root_lock(resolved_root):
            missing = _missing_prepared_paths(environment, required_paths)
    if missing:
        raise RuntimeError(f"[reference_prepare] missing required prepared asset(s) after setup: {', '.join(missing)}")
    frozen.write_text(_freeze(python))
    stamp.write_text(expected + "\n")
    return python


@contextmanager
def _shared_root_lock(root: Path) -> Iterator[bool]:
    """Acquire the shared advisory coordination lock matching ``trtmc_aiperf_qual.retention`` so
    reference preparation scripts publishing symlinks serialize against concurrent cache eviction
    without cross-root lock-ordering deadlocks."""
    del root
    lock_dir = Path(tempfile.gettempdir()) / f"trtmc-retention-locks-{os.getuid()}"
    try:
        lock_dir.mkdir(mode=0o700, exist_ok=True)
        st = os.lstat(lock_dir)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            yield False
            return
    except OSError:
        yield False
        return
    thread = threading.current_thread()
    held: set[str] = getattr(thread, "_trtmc_coord_locks", None)
    if held is None:
        held = set()
        setattr(thread, "_trtmc_coord_locks", held)
    key = "__trtmc_coord__"
    if key in held:
        yield True
        return
    lock_path = lock_dir / "coord.lock"
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(lock_path), flags, 0o600)
    except OSError:
        yield False
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    held.add(key)
    try:
        yield True
    finally:
        held.discard(key)
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass


def _snapshot_prepared_files(environment: Path) -> list[str]:
    ref_root = environment / "trtmc-reference"
    if not ref_root.exists():
        return []
    recorded: list[str] = []
    visited: set[tuple[int, int]] = set()
    stack: list[Path] = [ref_root]
    while stack:
        current = stack.pop()
        try:
            st = current.stat()
        except OSError:
            continue
        key = (st.st_dev, st.st_ino)
        if key in visited:
            continue
        visited.add(key)
        try:
            with os.scandir(current) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            candidate = Path(entry.path)
            if entry.is_symlink():
                rel = str(candidate.relative_to(environment))
                if candidate.is_dir():
                    recorded.append(f"{rel}/")
                    stack.append(candidate)
                else:
                    recorded.append(rel)
            elif entry.is_dir(follow_symlinks=False):
                stack.append(candidate)
            else:
                recorded.append(str(candidate.relative_to(environment)))
    return sorted(set(recorded))


def _missing_prepared_paths(environment: Path, required_paths: Sequence[str] = ()) -> list[str]:
    missing: list[str] = []
    env_root = environment.resolve()
    manifest = environment / PREPARED_FILES_MANIFEST
    if manifest.is_symlink() or (manifest.exists() and not manifest.is_file()):
        missing.append(PREPARED_FILES_MANIFEST)
    elif manifest.is_file():
        try:
            recorded = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            missing.append(PREPARED_FILES_MANIFEST)
        else:
            if not isinstance(recorded, list) or not recorded:
                missing.append(PREPARED_FILES_MANIFEST)
            else:
                for rel in recorded:
                    if not isinstance(rel, str) or not rel:
                        missing.append(PREPARED_FILES_MANIFEST)
                        break
                    is_dir_entry = rel.endswith("/")
                    clean_rel = rel.rstrip("/") if is_dir_entry else rel
                    rel_path = Path(clean_rel)
                    if not clean_rel or rel_path.is_absolute() or ".." in rel_path.parts:
                        missing.append(PREPARED_FILES_MANIFEST)
                        break
                    target = environment / clean_rel
                    if is_dir_entry:
                        if not target.is_dir():
                            missing.append(rel)
                    elif not target.is_file():
                        missing.append(rel)
    for rel in required_paths:
        if not rel:
            continue
        expect_dir = rel.endswith("/")
        clean_rel = rel.rstrip("/") if expect_dir else rel
        rel_path = Path(clean_rel)
        if not clean_rel or rel_path.is_absolute() or ".." in rel_path.parts:
            missing.append(rel)
            continue
        target = environment / rel_path
        try:
            exists = target.exists()
        except (OSError, RuntimeError):
            exists = False
        if not exists:
            missing.append(rel)
            continue
        try:
            has_symlink_component = False
            walk_p = environment
            for part in rel_path.parts:
                walk_p = walk_p / part
                if walk_p.is_symlink():
                    has_symlink_component = True
                    break
            if not has_symlink_component and not target.resolve().is_relative_to(env_root):
                missing.append(rel)
                continue
        except (OSError, RuntimeError):
            missing.append(rel)
            continue
        if expect_dir:
            if not target.is_dir():
                missing.append(rel)
                continue
            try:
                if not any(target.iterdir()):
                    missing.append(rel)
            except OSError:
                missing.append(rel)
        elif not target.is_file():
            missing.append(rel)
    return sorted(set(missing))


def _broken_symlinks(root: Path) -> list[Path]:
    """Return any dangling or looping symlinks under a prepared reference asset tree (following directory symlinks safely)."""
    try:
        if root.is_symlink() and not root.exists():
            return [root]
        if not root.is_dir():
            return []
    except (OSError, RuntimeError):
        return [root]
    broken: list[Path] = []
    visited: set[tuple[int, int]] = set()
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            st = current.stat()
        except (OSError, RuntimeError):
            broken.append(current)
            continue
        key = (st.st_dev, st.st_ino)
        if key in visited:
            continue
        visited.add(key)
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue
        for entry in entries:
            candidate = Path(entry.path)
            if entry.is_symlink():
                try:
                    candidate.resolve(strict=True)
                    is_dir = candidate.is_dir()
                except (OSError, RuntimeError):
                    broken.append(candidate)
                    continue
                if is_dir:
                    stack.append(candidate)
            elif entry.is_dir(follow_symlinks=False):
                stack.append(candidate)
    return broken


def _freeze(python: Path) -> str:
    """The environment's resolved packages (``pip freeze --all``), recorded at creation, verified at reuse."""
    return subprocess.run([str(python), "-m", "pip", "freeze", "--all"], capture_output=True, text=True,
                          check=True, timeout=300).stdout
