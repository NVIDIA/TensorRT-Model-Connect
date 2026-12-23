# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Candidate bundles, built on demand with trtmc-bench into the environment's bundle root.

Builds run in the model's reference environment (the serving interpreter plus the family's declared
requirements, as CI installs them before a build: some builds unpickle checkpoints with the family's
packages) and hold the host GPU lock. The catalog manifest is built as is; ``candidate.build``
overrides go through a descriptor derived from it. trtmc-bench reuses an existing bundle only when its
build receipt matches (catalog manifest or descriptor sha256, checkpoint snapshot revision, build
command, TRTMC core and family source digest, package versions) and rebuilds it otherwise.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import threading
import time
from collections.abc import Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Mapping

from .config import Environment
from .services import build_env, gpu_exclusive

BUILD_TIMEOUT_S = 3 * 3600
_PREFETCH_LOCK = threading.Lock()
_ACTIVE_PREFETCH_PROCS: set[subprocess.Popen[bytes]] = set()
_PREFETCH_GENERATION = 0
_PREFETCH_TOUCHED: ContextVar[set[str] | None] = ContextVar("_PREFETCH_TOUCHED", default=None)

# Diagnostic sub-phases of build-failed so operators can immediately separate asset downloads,
# reference-env setup, C++ family DSO builds, model support resolution, TensorRT compilation,
# bundle inspection, and native worker loading.
BUILD_PHASES = (
    "asset_fetch",
    "ref_env_install",
    "reference_prepare",
    "family_dso_build",
    "support_resolution",
    "engine_build",
    "bundle_inspect",
    "worker_load",
)

_CMAKE_SHARED_RE = re.compile(r"add_library\s*\(\s*([A-Za-z0-9_.-]+)\s+SHARED\b")
_CMAKE_OUTPUT_NAME_RE = re.compile(
    r"set_target_properties\s*\(\s*([A-Za-z0-9_.-]+)\b[^)]*\bOUTPUT_NAME\s+\"?([A-Za-z0-9_.-]+)\"?",
    re.DOTALL,
)

_PHASE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "reference_prepare",
        (
            "[reference_prepare]",
            "reference_prepare",
            "prepared model directory is missing",
            "preparation script not found",
            "preparation input not found",
        ),
    ),
    (
        "ref_env_install",
        (
            "[ref_env_install]",
            "ref_env_install",
            "reference environment for ",
            "requirements file not found",
            "resolutionimpossible",
            "no matching distribution found",
            "failed building wheel for",
            "subprocess-exited-with-error",
            "-m pip install",
        ),
    ),
    (
        "family_dso_build",
        (
            "family_dso_build",
            "missing family runtime dso",
            "libtrtmc_model_",
            "cannot open shared object file",
            "dlopen",
            "undefined symbol:",
            "cmake error",
            "ninja: build stopped",
        ),
    ),
    (
        "bundle_inspect",
        (
            "bundle_inspect",
            "cannot inspect bundle",
            "invalid bundle inspection result",
            "bundle identity mismatch",
            "bundle checkpoint mismatch",
            "trtmc inspect",
        ),
    ),
    (
        "worker_load",
        (
            "worker_load",
            "trtmc_benchmark_worker",
            "worker startup timed out",
            "worker startup",
            "worker exited",
            "worker failed",
            "worker timed out",
            "worker emitted a non-protocol line",
            "worker returned an unsupported",
            "load_task",
            "family factory task mismatch",
        ),
    ),
    (
        "asset_fetch",
        (
            "asset_fetch",
            "cannot download external file",
            "cannot materialize checkpoint",
            "gatedrepoerror",
            "repositorynotfounderror",
            "localentrynotfounderror",
            "entrynotfounderror",
            "hfhubhttperror",
            "401 client error",
            "403 client error",
            "404 client error",
            "snapshot_download",
            "connectionerror",
            "readtimeout",
        ),
    ),
    (
        "support_resolution",
        (
            "support_resolution",
            "benchmark capacity planning",
            "model_support",
            "resolve_model",
            "no matching family",
            "no family supports model",
            "multiple families support this model",
            "does not support this model",
            "unknown family ",
            "unsupported model",
            "unrecognized configuration class",
            "does not recognize this architecture",
            "trust_remote_code",
            "has no hf_id",
            "model directory does not exist",
        ),
    ),
)

_EXPLICIT_PHASE_RE = re.compile(r"\[([a-z_]+)\]")
_BUILD_PHASE_SET = frozenset(BUILD_PHASES)


def _extract_explicit_phase(text: str) -> str | None:
    matches = [tag for tag in _EXPLICIT_PHASE_RE.findall(text.lower()) if tag in _BUILD_PHASE_SET]
    return matches[-1] if matches else None


def classify_build_phase(
    reason: str, log_text: str = "", *, default: str | None = "engine_build"
) -> str | None:
    """Classify a build/setup failure into one of the 8 canonical ``BUILD_PHASES``.

    Structured ``[<phase>]`` markers emitted at failure sources take precedence over heuristic log matching.
    """
    explicit = _extract_explicit_phase(reason) or _extract_explicit_phase(log_text)
    if explicit is not None:
        return explicit
    combined = f"{reason}\n{log_text}".lower()
    for phase, markers in _PHASE_PATTERNS:
        if any(marker in combined for marker in markers):
            return phase
    if default is None:
        return None
    return default if default in BUILD_PHASES else "engine_build"


def expected_family_dsos(repo: Path, family: str) -> list[str]:
    """Required family model runtime plugin shared libraries declared by ``families/<family>/runtime/CMakeLists.txt``."""
    if not family:
        return []
    cmake = repo / "families" / family / "runtime" / "CMakeLists.txt"
    if not cmake.is_file():
        return []
    text = re.sub(r"#[^\n]*", "", cmake.read_text(errors="replace"))
    targets = [t for t in _CMAKE_SHARED_RE.findall(text) if t.startswith("trtmc_model_")]
    if not targets:
        return []
    output_names = dict(_CMAKE_OUTPUT_NAME_RE.findall(text))
    dsos: list[str] = []
    for target in targets:
        stem = output_names.get(target, target)
        filename = (
            stem
            if stem.endswith(".so")
            else (f"{stem}.so" if stem.startswith("lib") else f"lib{stem}.so")
        )
        if filename not in dsos:
            dsos.append(filename)
    return dsos


def has_populated_runtime_root(runtime_root: Path) -> bool:
    """True when ``runtime_root`` holds compiled TRTMC shared libraries (distinguishing real hosts from empty mocks)."""
    if not runtime_root.is_dir():
        return False
    return any(runtime_root.glob("libtrtmc_*.so"))


def missing_family_dsos(environment: Environment, model: Mapping[str, Any]) -> list[str]:
    """Return any expected ``libtrtmc_model_<family>.so`` files absent from ``runtime_root``."""
    repo_raw = environment.values.get("repo")
    runtime_raw = environment.values.get("runtime_root")
    family = str(model.get("family") or "")
    if not repo_raw or not runtime_raw or not family:
        return []
    runtime_root = Path(str(runtime_raw))
    expected = expected_family_dsos(Path(str(repo_raw)), family)
    if not expected:
        return []
    return [name for name in expected if not (runtime_root / name).is_file()]


def bundle_path(environment: Environment, model: Mapping[str, Any]) -> Path:
    return environment.path("bundle_root") / model["candidate"]["bundle"]


def _absolute_assets(value: Any, root: Path) -> Any:
    """Catalog testcase assets are relative to the manifest's tests/ directory; a descriptor elsewhere
    needs them absolute."""
    if isinstance(value, dict):
        return {key: _absolute_assets(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [_absolute_assets(item, root) for item in value]
    if (
        isinstance(value, str)
        and value
        and not value.startswith("/")
        and len(value) < 256
        and "\n" not in value
    ):
        try:
            if (root / value).exists():
                return str((root / value).resolve())
        except OSError:  # not a path (for example a long prompt)
            pass
    return value


def _descriptor(model: Mapping[str, Any], work: Path, python: str | None) -> Path | None:
    """A model descriptor with config/models' build overrides (None: the catalog manifest as is). A
    ``model_directory`` (relative to the reference environment, prepared by the family's reference/prepare.py)
    replaces the checkpoint for families whose build reads an upstream checkout."""
    candidate = model["candidate"]
    if not candidate.get("build") and not candidate.get("model_directory"):
        return None
    manifest_path = Path(candidate["manifest"])
    manifest = {**json.loads(manifest_path.read_text()), **(candidate.get("build") or {})}
    manifest["testcases"] = _absolute_assets(
        manifest.get("testcases", []), manifest_path.parent.parent
    )
    if candidate.get("model_directory"):
        if not python:
            raise RuntimeError(
                "[reference_prepare] a model_directory build needs the model's reference environment"
            )
        env_root = Path(python).parent.parent
        directory = (env_root / candidate["model_directory"]).resolve()
        if not directory.is_dir():
            raise RuntimeError(
                f"[reference_prepare] prepared model directory is missing: {directory}"
            )
        missing_files = [
            rel
            for rel in (candidate.get("required_files") or ())
            if isinstance(rel, str) and rel and not (directory / rel).is_file()
        ]
        if missing_files:
            raise RuntimeError(
                f"[reference_prepare] prepared model directory {directory} is missing required file(s): "
                f"{', '.join(missing_files)}"
            )
        manifest.update(hf_id=str(directory), hf_revision="")
    work.mkdir(parents=True, exist_ok=True)
    path = work / "candidate-model.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def _benchmark_sequence_length(
    environment: Environment, model: Mapping[str, Any], work: Path
) -> None:
    """Size an opted-in bundle from the actual prepared gold requests, without changing those requests.

    The model configuration supplies extra tokens added by its runtime. All family semantics stay in
    that configuration; this function only counts prepared prompt tokens with the pinned tokenizer.
    """
    candidate = model["candidate"]
    settings = candidate.get("benchmark_sequence_length")
    if settings is None:
        return
    from . import absolute

    try:
        extra = int(settings.get("extra_tokens", 0))
        if extra < 0:
            raise ValueError("extra_tokens must be non-negative")
        tokenizer = absolute._candidate_tokenizer(model)
        suites = {}
        for item in model.get("absolute") or []:
            if not item.get("metric") or item.get("fit_prompt") or item.get("pair_format"):
                raise ValueError("benchmark_sequence_length needs independent gold prompt requests")
            problems = absolute.plan(environment, model, item)
            lengths = []
            for problem in problems:
                prompt = problem["request"].get("prompt")
                if not isinstance(prompt, str):
                    raise ValueError(
                        "benchmark_sequence_length requires a text prompt in every request"
                    )
                lengths.append(len(tokenizer(prompt, add_special_tokens=True)["input_ids"]) + extra)
            if not lengths:
                raise ValueError(f"{item['suite']}: no benchmark requests")
            suites[item["suite"]] = {
                "requests": len(lengths),
                "required_sequence_length": max(lengths),
            }
        if not suites:
            raise ValueError("benchmark_sequence_length needs at least one gold suite")
        required = max(suite["required_sequence_length"] for suite in suites.values())
        length = max(int(candidate.get("max_sequence_length") or 0), required)
    except Exception as error:  # noqa: BLE001 - capacity planning must fail before any GPU build
        raise RuntimeError(f"benchmark capacity planning: {error}") from error
    candidate["build"] = {**candidate.get("build", {}), "max_sequence_length": length}
    candidate["max_sequence_length"] = length
    work.mkdir(parents=True, exist_ok=True)
    (work / "benchmark-capacity.json").write_text(
        json.dumps(
            {
                "tokenizer": absolute.tokenizer_source(model),
                "extra_tokens": extra,
                "suites": suites,
                "required_sequence_length": required,
                "build_sequence_length": length,
            },
            indent=2,
        )
        + "\n"
    )


def build_command(
    environment: Environment, model: Mapping[str, Any], work: Path, python: str | None = None
) -> list[str]:
    _benchmark_sequence_length(environment, model, work)
    descriptor = _descriptor(model, work, python)
    target = (
        ["--model", str(descriptor)]
        if descriptor
        else [
            "--manifest-root",
            str(environment.path("repo") / "families"),
            "--model",
            model["catalog_profile"],
        ]
    )
    return [
        python or str(environment["serve_python"]),
        "-m",
        "trtmc_benchmark",
        "run",
        *target,
        "--bundle-cache",
        str(environment["bundle_root"]),
        "--prepare-only",
        "--runtime-root",
        str(environment["runtime_root"]),
        "--worker",
        str(environment["worker"]),
        "-o",
        str(work / "prepare"),
    ]


_DIAGNOSTIC_PREFIX = "TRTMC_DIAGNOSTIC_JSON="


def _read_tail(path: Path, max_bytes: int = 16384) -> str:
    try:
        if not path.is_file():
            return ""
        size = path.stat().st_size
        with open(path, "rb") as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _parse_benchmark_diagnostic(log_text: str) -> dict[str, Any] | None:
    """Extract the last ``TRTMC_DIAGNOSTIC_JSON=`` payload emitted by ``trtmc_benchmark``."""
    for line in reversed(log_text.splitlines()):
        idx = line.find(_DIAGNOSTIC_PREFIX)
        if idx < 0:
            continue
        raw = line[idx + len(_DIAGNOSTIC_PREFIX) :].strip()
        try:
            parsed = json.loads(raw)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _diagnostic_artifact_tails(
    diagnostic: Mapping[str, Any] | None, *, allowed_roots: Sequence[Path]
) -> str:
    """Read bounded tails from child stdout/stderr artifacts referenced by the current build invocation."""
    if not isinstance(diagnostic, Mapping):
        return ""
    artifacts = diagnostic.get("artifacts")
    raw_paths: list[str] = []
    if isinstance(artifacts, Mapping):
        for key in ("stderr", "stdout"):
            raw = artifacts.get(key)
            if isinstance(raw, str) and raw:
                raw_paths.append(raw)
    elif isinstance(artifacts, list):
        # BenchmarkError.command_diagnostic() emits [{"label": ..., "path": ...}, ...].
        ordered = sorted(
            (
                item
                for item in artifacts
                if isinstance(item, Mapping) and isinstance(item.get("path"), str)
            ),
            key=lambda item: 0 if "stderr" in str(item.get("label") or "").lower() else 1,
        )
        for item in ordered:
            raw = str(item.get("path") or "")
            if raw:
                raw_paths.append(raw)
    if not raw_paths:
        return ""
    roots = [root.resolve() for root in allowed_roots]
    chunks: list[str] = []
    seen: set[Path] = set()
    for raw in raw_paths:
        candidate = Path(raw)
        if candidate.is_symlink():
            continue
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if (
            resolved in seen
            or not resolved.is_file()
            or not any(resolved.is_relative_to(root) for root in roots)
        ):
            continue
        seen.add(resolved)
        tail = _read_tail(resolved, 16384)
        if tail:
            chunks.append(tail)
    return "\n".join(chunks)


def _failure_reason(log: Path, child_text: str = "") -> str:
    if child_text:
        child_lines = [line.strip() for line in child_text.splitlines() if line.strip()]
        child_errors = [
            line
            for line in child_lines
            if "rror" in line or "Exception" in line or "failed" in line.lower()
        ]
        if child_errors:
            return child_errors[-1][:300]
    lines = log.read_text(errors="replace").splitlines() if log.is_file() else []
    errors = [
        line
        for line in lines
        if "rror" in line and not line.lstrip().startswith(_DIAGNOSTIC_PREFIX)
    ]
    return (errors or lines[-3:] or [""])[-1][:300]


def _state(path: Path) -> tuple[str | None, int | None]:
    """The bundle's trtmc-bench build receipt and modification time (None when absent)."""
    receipt = path.with_suffix(path.suffix + ".benchmark.json")
    return (
        receipt.read_text() if receipt.is_file() else None,
        path.stat().st_mtime_ns if path.is_file() else None,
    )


def ensure_bundle(
    environment: Environment, model: Mapping[str, Any], out: Path, python: str | None = None
) -> dict[str, Any]:
    """Prepare the candidate bundle (trtmc-bench reuses it when its build receipt matches, else rebuilds):
    {"status": reused | built | failed, ...}."""
    path = bundle_path(environment, model)
    before = _state(path)
    preexisting = before[1] is not None
    work = out / "artifacts" / "build"
    work.mkdir(parents=True, exist_ok=True)
    log = work / "build.log"
    started = time.time()
    try:
        command = build_command(environment, model, work, python)
    except RuntimeError as error:
        reason = str(error)
        return {
            "status": "failed",
            "build_phase": classify_build_phase(reason, default="support_resolution"),
            "exit": None,
            "reason": reason,
            "log": str(log),
            "preexisting": preexisting,
        }
    (work / "command.json").write_text(json.dumps(command))
    env = build_env(environment)
    # trtmc-bench stops a build after its own limit (1 h by default): the qualification's limit applies instead,
    # unless the environment's build_env states one.
    env.setdefault("TRTMC_BENCH_BUILD_TIMEOUT_S", str(BUILD_TIMEOUT_S))
    if cached(
        environment, model
    ):  # the build reads the cache; gated repositories refuse anonymous checks
        env["HF_HUB_OFFLINE"] = "1"
    with gpu_exclusive(environment), open(log, "w") as handle:
        try:  # the margin covers checkpoint staging before trtmc-bench starts its build clock
            code = subprocess.run(
                command,
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=environment.path("repo"),
                timeout=BUILD_TIMEOUT_S + 600,
            ).returncode
        except subprocess.TimeoutExpired:
            code = None
    seconds = round(time.time() - started)
    if code == 0 and path.is_file():
        reused = preexisting and _state(path) == before
        return {
            "status": "reused" if reused else "built",
            "bundle": str(path),
            "seconds": seconds,
            "preexisting": preexisting,
            **identity(path),
        }
    log_text = _read_tail(log, 32768) if log.is_file() else ""
    diagnostic = _parse_benchmark_diagnostic(log_text)
    child_text = _diagnostic_artifact_tails(diagnostic, allowed_roots=(out, path.parent))
    diag_meta = " ".join(
        str((diagnostic or {}).get(k) or "") for k in ("stage", "domain", "code", "message")
    )
    reason = (
        _failure_reason(log, child_text)
        if code is not None
        else f"build timed out after {BUILD_TIMEOUT_S} s"
    )
    combined_logs = "\n".join(part for part in (diag_meta, child_text, log_text) if part)
    phase = classify_build_phase(reason, combined_logs, default="engine_build")
    return {
        "status": "failed",
        "build_phase": phase,
        "exit": code,
        "reason": reason,
        "log": str(log),
        "seconds": seconds,
        "preexisting": preexisting,
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(16 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def identity(path: Path) -> dict[str, Any]:
    """The bundle that received the verdict: TensorRT builds are not bit-reproducible, so the build inputs alone
    do not identify it. sha256 of the bundle file and of its trtmc-bench receipt."""
    receipt = path.with_suffix(path.suffix + ".benchmark.json")
    return {
        "bundle_bytes": path.stat().st_size,
        "bundle_sha256": file_sha256(path),
        "receipt_sha256": file_sha256(receipt) if receipt.is_file() else None,
    }


def cached(environment: Environment, model: Mapping[str, Any]) -> bool:
    """Every checkpoint the model's run reads is in the hub cache (at its pinned revision)."""
    targets = _download_targets(model)
    if not environment.values.get("serve_python") or not targets:
        return False
    command = [
        str(environment["serve_python"]),
        "-c",
        "import sys; from huggingface_hub import snapshot_download; "
        "[snapshot_download(r, revision=v or None, local_files_only=True) for r, v in zip(sys.argv[1::2], sys.argv[2::2])]",
    ]
    for repo, revision in targets:
        command += [repo, str(revision or "")]
    env = {**build_env(environment), "HF_HUB_OFFLINE": "1"}
    return subprocess.run(command, env=env, capture_output=True, timeout=600).returncode == 0


def _kill_process_group(proc: subprocess.Popen[Any]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


def abort_prefetch() -> None:
    """Immediately terminate any in-flight lookahead prefetch subprocesses on orchestrator interruption."""
    global _PREFETCH_GENERATION
    with _PREFETCH_LOCK:
        _PREFETCH_GENERATION += 1
        procs = list(_ACTIVE_PREFETCH_PROCS)
    for proc in procs:
        _kill_process_group(proc)


def _terminate_prefetch_proc(proc: subprocess.Popen[Any]) -> None:
    _kill_process_group(proc)
    deadline = time.monotonic() + 5.0
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            proc.wait(timeout=min(0.2, max(0.01, deadline - time.monotonic())))
        except subprocess.TimeoutExpired:
            break
        except KeyboardInterrupt:
            _kill_process_group(proc)


def prefetch(environment: Environment, model: Mapping[str, Any]) -> None:
    """Download the model's checkpoints outside the GPU lock, the way the build resolves them."""
    with _PREFETCH_LOCK:
        gen = _PREFETCH_GENERATION
    touched_sink = _PREFETCH_TOUCHED.get()
    for repo, revision in _download_targets(model):
        with _PREFETCH_LOCK:
            if _PREFETCH_GENERATION != gen:
                return
        proc = subprocess.Popen(
            [
                str(environment["serve_python"]),
                "-c",
                "import sys; from tensorrt_model_connect.model_support import resolve_model; "
                "resolve_model(sys.argv[1], sys.argv[2] or None)",
                repo,
                str(revision or ""),
            ],
            env=build_env(environment),
            cwd=environment.path("repo"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        if touched_sink is not None:
            touched_sink.add(repo)
        with _PREFETCH_LOCK:
            if _PREFETCH_GENERATION != gen:
                _terminate_prefetch_proc(proc)
                return
            _ACTIVE_PREFETCH_PROCS.add(proc)
        deadline = time.monotonic() + BUILD_TIMEOUT_S
        try:
            while True:
                with _PREFETCH_LOCK:
                    aborted = _PREFETCH_GENERATION != gen
                if aborted or time.monotonic() >= deadline:
                    _terminate_prefetch_proc(proc)
                    if aborted:
                        return
                    break
                try:
                    proc.wait(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            _terminate_prefetch_proc(proc)
            raise
        finally:
            if proc.poll() is None:
                _terminate_prefetch_proc(proc)
            with _PREFETCH_LOCK:
                _ACTIVE_PREFETCH_PROCS.discard(proc)


def _manifest_hf_dependencies(model: Mapping[str, Any]) -> list[tuple[str, str | None]]:
    manifest_path = (model.get("candidate") or {}).get("manifest")
    if not manifest_path:
        return []
    try:
        raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    dependencies: list[tuple[str, str | None]] = []
    for entry in raw.get("hf_dependencies") or ():
        if not isinstance(entry, Mapping):
            continue
        repo_id = entry.get("repo_id")
        if isinstance(repo_id, str) and repo_id.strip():
            revision = entry.get("revision")
            dependencies.append((repo_id.strip(), str(revision).strip() if revision else None))
    return dependencies


def _download_targets(model: Mapping[str, Any]) -> list[tuple[str, str | None]]:
    if model["candidate"].get("model_directory"):
        return []
    from .models import checkpoints

    seen: set[tuple[str, str | None]] = set()
    targets: list[tuple[str, str | None]] = []
    for repo in sorted(checkpoints(model)):
        pair = (repo, _revision(model, repo))
        if pair not in seen:
            seen.add(pair)
            targets.append(pair)
    for pair in _manifest_hf_dependencies(model):
        if pair not in seen:
            seen.add(pair)
            targets.append(pair)
    return targets


def _downloads(model: Mapping[str, Any]) -> list[str]:
    return sorted({repo for repo, _ in _download_targets(model)})


def _revision(model: Mapping[str, Any], repo: str) -> str | None:
    if repo == model["candidate"].get("checkpoint"):
        return model["candidate"].get("revision")
    reference = model.get("reference") or {}
    if repo == reference.get("model"):
        return reference.get("revision")
    for dep_repo, dep_rev in _manifest_hf_dependencies(model):
        if dep_repo == repo:
            return dep_rev
    return None
