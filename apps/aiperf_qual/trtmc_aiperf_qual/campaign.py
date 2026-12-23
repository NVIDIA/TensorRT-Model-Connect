# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qualify many models: build -> qualify -> retention per model, then one merged summary.

``run_one`` is the per-model flow (``run``); ``run_all`` runs a batch sequentially (``run-all``),
grouping profiles that share a checkpoint so a deleted checkpoint is never downloaded twice, and
downloading the next profile's checkpoint while the current one runs. A profile whose output
directory holds a final result is skipped unless ``rerun`` (the old directory is then kept aside as
``<profile>.<timestamp>``). ``summary`` merges result roots, for example one per host.
"""

from __future__ import annotations

import collections
import contextvars
import copy
import functools
import hashlib
import json
import os
import re
import socket
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import bundles, gold_metrics, retention
from .bundles import prefetch
from .config import Environment
from .judge import qualifying
from .models import checkpoints
from .compat import report as normalized_report
from .report import acc_value, plain
from .services import platform_fingerprint, reference_python

KEPT_ASIDE = re.compile(r"\.\d{10}$")  # <profile>.<unix time> of a previous run
RUN_KEY = "run-key.txt"
PACKAGE = (
    Path(__file__).resolve().parent.parent
)  # apps/aiperf_qual: the harness code and configuration


def harness_digest() -> str:
    """sha256 of the harness sources and configuration (the code that produced a result)."""
    digest = hashlib.sha256()
    for path in sorted(PACKAGE.rglob("*")):
        if (
            path.suffix in (".py", ".yaml")
            and "__pycache__" not in path.parts
            and "tests" not in path.parts
        ):
            digest.update(str(path.relative_to(PACKAGE)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


SOURCE_SUFFIXES = (".py", ".yaml", ".json", ".txt")


@functools.lru_cache(maxsize=None)
def tree_digest(root: str) -> str:
    """sha256 of the source files (``SOURCE_SUFFIXES``) below ``root``, symlinks followed; "" when absent."""
    if not Path(root).is_dir():
        return ""
    paths = []
    for directory, names, files in os.walk(root, followlinks=True):
        names[:] = [name for name in names if name != "__pycache__"]
        paths += [Path(directory) / name for name in files if name.endswith(SOURCE_SUFFIXES)]
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


@functools.lru_cache(maxsize=None)
def runtime_digest(worker: str, runtime_root: str) -> str:
    """sha256 over the contents of what a run loads from the TRTMC build: the worker binary and the shared libraries
    under the runtime root (by relative path). Build logs and timestamps are left out, so two hosts that built the
    same sources agree."""
    digest = hashlib.sha256()
    if Path(worker).is_file():
        digest.update(b"worker\0" + hashlib.sha256(Path(worker).read_bytes()).digest())
    root = Path(runtime_root)
    libraries = (
        sorted(
            {
                path
                for pattern in ("*.so", "*.so.*")
                for path in root.rglob(pattern)
                if path.is_file()
            }
        )
        if root.is_dir()
        else []
    )
    for path in libraries:
        digest.update(
            str(path.relative_to(root)).encode()
            + b"\0"
            + hashlib.sha256(path.read_bytes()).digest()
        )
    return digest.hexdigest()


def code_digests(environment: Environment, model: Mapping[str, Any]) -> dict[str, str]:
    """The code a model's run executes besides the harness: the serving package, TRTMC (core, trtmc-bench,
    the worker and runtime), and the model's family (its TRTMC implementation and native adapter files)."""
    repo = environment.path("repo") if environment.values.get("repo") else PACKAGE.parent.parent
    return {
        "serving": tree_digest(str(PACKAGE.parent / "perf_serving" / "trtmc_perf_serving")),
        "core": tree_digest(str(repo / "core")),
        "benchmark": tree_digest(str(repo / "apps" / "benchmark" / "trtmc_benchmark")),
        "family": tree_digest(str(repo / "families" / str(model.get("family") or "")))
        if model.get("family")
        else "",
        "runtime": runtime_digest(
            str(environment.values.get("worker") or ""),
            str(environment.values.get("runtime_root") or ""),
        ),
    }


@functools.lru_cache(maxsize=None)
def dependencies_digest(python: str) -> str:
    """sha256 of an interpreter's ``pip freeze`` (its resolved dependencies), "" when it cannot tell."""
    import subprocess

    try:
        frozen = subprocess.run(
            [python, "-m", "pip", "freeze", "--all"],
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    # A package installed from a local path names that path (a temporary directory for the AIPerf plugins); its
    # code is in the harness and code digests, so only its name and the local origin count here.
    frozen = re.sub(r"^(\S+) @ file://\S+$", r"\1 @ local", frozen, flags=re.MULTILINE)
    return hashlib.sha256(frozen.encode()).hexdigest()


def run_key(environment: Environment, model: Mapping[str, Any]) -> str:
    """Identity of a run: the resolved model configuration, the harness, the code it executes
    (``code_digests``), the mode (smoke / formal), and the resolved dependencies of the serving, AIPerf, and
    reference interpreters. A finished result counts only under the same key."""
    mode = "smoke" if environment.values.get("smoke") else "formal"
    pythons = {str(environment.values.get("serve_python") or ""), sys.executable}
    reference = model.get("reference") or {}
    if (reference.get("requirements") or reference.get("prepare")) and environment.values.get(
        "reference_env_root"
    ):
        try:
            pythons.add(reference_python(environment, dict(model)))
        except Exception:  # noqa: BLE001 - the run itself reports the environment failure
            pythons.add("reference-environment-unavailable")
    dependencies = {
        python: dependencies_digest(python)
        for python in sorted(pythons)
        if python and Path(python).exists()
    }
    uses_compile = reference.get("mode") == "compile" or "compile" in (
        (model.get("performance") or {}).get("reference_modes") or ()
    )
    extra = {}
    if uses_compile:
        from . import absolute

        extra["compile_budgets"] = {
            "probe_timeout_s": absolute.compile_probe_budget(environment, model),
            "request_timeout_s": absolute.compile_request_timeout(environment, model),
        }
    text = json.dumps(
        {
            "model": model,
            "harness": harness_digest(),
            "code": code_digests(environment, model),
            "mode": mode,
            "dependencies": dependencies,
            **extra,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(text.encode()).hexdigest()


def qualify(model: dict[str, Any], environment: Environment, out: Path) -> dict[str, Any]:
    """runner.qualify, imported on use: ``summary`` runs where AIPerf is not installed."""
    from .runner import qualify as run

    return run(model, environment, out)


def _error(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"[:300]


def set_aside(out: Path) -> Path | None:
    """Keep a previous run's directory as ``<name>.<unix time>`` so its results cannot stand in for
    the new run's (a failed rebuild must not leave an older pass visible)."""
    if not out.exists() or not any(out.iterdir()):
        return None
    kept = out.with_name(f"{out.name}.{int(time.time())}")
    while (
        kept.exists()
    ):  # two runs in the same second: wait for the next (KEPT_ASIDE expects seconds)
        time.sleep(1)
        kept = out.with_name(f"{out.name}.{int(time.time())}")
    out.rename(kept)
    return kept


def warm_selections(environment: Environment, model: Mapping[str, Any]) -> None:
    """The plugin benchmarks' Acc selections (dataset loading and length filtering), computed into the shared
    selection cache while the bundle builds; the run's own plan reads them back. Best effort: a failure here
    leaves the plan to compute (and report) it."""
    from . import absolute

    for item in model.get("absolute") or []:
        if not item.get("metric") and item.get("plugin"):
            try:
                absolute.plan(environment, model, item)
            except Exception:  # noqa: BLE001 - the run's plan recomputes and reports it
                pass


def _sandbox_run_key(
    environment: Environment,
    model: Mapping[str, Any],
    out: Path,
    reason: str,
    blocked_by: str = "code_sandbox",
) -> str:
    # Note (Jiaxin Deng): A blocked run must not prepare reference dependencies just to identify its result.
    value = {
        "model": model,
        "harness": harness_digest(),
        "smoke": bool(environment.values.get("smoke")),
        "blocked_by": blocked_by,
        "reason": reason,
        "protected_roots": gold_metrics.protected_roots(environment.values, out),
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _blocked_result(
    environment: Environment,
    model: Mapping[str, Any],
    out: Path,
    started: float,
    blocked_by: str,
    reason: str,
    key_reason: str | None = None,
) -> dict[str, Any]:
    record = {
        "profile": model["model"],
        "task": model.get("task"),
        "category": "environment-blocked",
        "failure_type": "environment",
        "blocked_by": blocked_by,
        "reason": reason,
        "seconds": round(time.time() - started),
    }
    key = _sandbox_run_key(
        environment, model, out, reason if key_reason is None else key_reason, blocked_by
    )
    (out / RUN_KEY).write_text(key + "\n")
    (out / "error.json").write_text(json.dumps(record, indent=2))
    return record


def _sandbox_blocked_result(
    environment: Environment,
    model: Mapping[str, Any],
    out: Path,
    started: float,
    error: gold_metrics.SandboxUnavailable,
) -> dict[str, Any]:
    return _blocked_result(
        environment, model, out, started, "code_sandbox", _error(error), str(error)
    )


_GPU_ARCH: dict[str, str] = {}


def device_capacity_limit(environment: Environment, model: Mapping[str, Any]) -> str | None:
    """Why the serving GPU cannot hold the model: its ``capacity_limits`` entry for this GPU architecture, else
    None. Only a model that declares limits reads the platform."""
    limits = model.get("capacity_limits") or {}
    if not limits:
        return None
    python = str(environment["serve_python"])
    if python not in _GPU_ARCH:
        _GPU_ARCH[python] = str(
            platform_fingerprint(environment)["fingerprint"].get("gpu_arch", "unknown")
        )
    arch = _GPU_ARCH[python]
    return f"device capacity ({arch}): {limits[arch]}" if arch in limits else None


def _probe_capacity(
    environment: Environment, model: Mapping[str, Any]
) -> tuple[str | None, str | None]:
    """(capacity limit, probe failure): a platform probe that fails is the profile's error, never built past."""
    try:
        return device_capacity_limit(environment, model), None
    except Exception as error:  # noqa: BLE001 - reported as the profile's result
        return None, f"platform probe for capacity_limits failed: {_error(error)}"


_FAILURE_PHASES = frozenset(
    {
        "family_dso_build",
        "worker_load",
        "bundle_inspect",
        "asset_fetch",
        "ref_env_install",
        "reference_prepare",
    }
)
_EVICTABLE_FAILURE_CATEGORIES = ("error", "build-failed", "smoke-fail")
_IN_RUN_ALL: contextvars.ContextVar[bool] = contextvars.ContextVar("_IN_RUN_ALL", default=False)


def _missing_family_dsos(environment: Environment, model: Mapping[str, Any]) -> list[str]:
    runtime_raw = environment.values.get("runtime_root")
    check_dso = bool(environment.values.get("require_family_dso")) or (
        bool(runtime_raw) and bundles.has_populated_runtime_root(Path(str(runtime_raw)))
    )
    return bundles.missing_family_dsos(environment, model) if check_dso else []


def _dso_run_key(
    environment: Environment, model: Mapping[str, Any], missing_dsos: Sequence[str]
) -> str:
    value = {
        "model": model,
        "harness": harness_digest(),
        "smoke": bool(environment.values.get("smoke")),
        "blocked_by": "family_dso_build",
        "runtime_root": str(environment.values.get("runtime_root") or ""),
        "missing_dsos": list(missing_dsos),
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _classify_report_failure_phase(report: Mapping[str, Any]) -> str | None:
    """Classify candidate/runtime startup errors captured inside ``report['errors']`` (such as worker_load)."""
    category = (report.get("verdict") or {}).get("category")
    if category not in ("error", "smoke-fail"):
        return None
    errors = report.get("errors")
    if not isinstance(errors, Mapping) or not errors:
        return None
    ordered_keys = ["candidate", *[k for k in errors if k != "candidate"]]
    for key in ordered_keys:
        text = errors.get(key)
        if not isinstance(text, str) or not text:
            continue
        phase = bundles.classify_build_phase(text, default=None)
        if phase in _FAILURE_PHASES:
            return phase
    return None


def _bundle_dir_rel(item: Mapping[str, Any]) -> str | None:
    rel = (item.get("candidate") or {}).get("bundle")
    if not rel:
        return None
    parent = Path(str(rel)).parent
    return None if parent == Path(".") else str(parent)


def _finished_failure_evidence(out: Path, category: str) -> dict[str, Any]:
    """Read persisted failure ownership, artifact identities, and failure timestamp for a resumed failure result."""
    evidence: dict[str, Any] = {
        "owns_checkpoint": False,
        "touched_checkpoints": None,
        "bundle_built": None,
        "bundle_touched": None,
        "bundle_owned_files": None,
        "bundle_artifact_fingerprint": None,
        "checkpoint_fingerprints": None,
        "failed_at": None,
    }
    if category not in _EVICTABLE_FAILURE_CATEGORIES:
        return evidence
    sources: list[tuple[str, Mapping[str, Any], float]] = []
    for name in ("retention.json", "error.json", "build.json", "report.json"):
        path = out / name
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text())
            mtime = path.stat().st_mtime
        except (OSError, ValueError):
            continue
        if isinstance(data, Mapping):
            sources.append((name, data, mtime))

    # Extract persisted failure_evidence (from retention.json) or build.json / error.json fields.
    for name, data, mtime in sources:
        fe = data.get("failure_evidence") if name == "retention.json" else data
        if not isinstance(fe, Mapping):
            continue
        if name == "build.json" and data.get("status") != "failed":
            # Passed build followed by report error/smoke-fail still recorded bundle and checkpoint ownership in build.json.
            if evidence["bundle_built"] is None:
                if "bundle_built" in data:
                    evidence["bundle_built"] = bool(data["bundle_built"])
                if "bundle_touched" in data:
                    evidence["bundle_touched"] = bool(data["bundle_touched"])
                if isinstance(data.get("bundle_owned_files"), list):
                    evidence["bundle_owned_files"] = [
                        str(r) for r in data["bundle_owned_files"] if isinstance(r, str)
                    ]
                if isinstance(data.get("bundle_artifact_fingerprint"), Mapping):
                    evidence["bundle_artifact_fingerprint"] = dict(
                        data["bundle_artifact_fingerprint"]
                    )
            if evidence["touched_checkpoints"] is None and isinstance(
                data.get("touched_checkpoints"), list
            ):
                evidence["touched_checkpoints"] = [
                    str(r) for r in data["touched_checkpoints"] if isinstance(r, str) and r
                ]
            continue
        if evidence["failed_at"] is None and isinstance(fe.get("failed_at"), (int, float)):
            evidence["failed_at"] = float(fe["failed_at"])
        if evidence["touched_checkpoints"] is None and isinstance(
            fe.get("touched_checkpoints"), list
        ):
            evidence["touched_checkpoints"] = [
                str(r) for r in fe["touched_checkpoints"] if isinstance(r, str) and r
            ]
        if evidence["bundle_built"] is None and "bundle_built" in fe:
            evidence["bundle_built"] = bool(fe["bundle_built"])
        if evidence["bundle_touched"] is None and "bundle_touched" in fe:
            evidence["bundle_touched"] = bool(fe["bundle_touched"])
        if evidence["bundle_owned_files"] is None and isinstance(
            fe.get("bundle_owned_files"), list
        ):
            evidence["bundle_owned_files"] = [
                str(r) for r in fe["bundle_owned_files"] if isinstance(r, str)
            ]
        if evidence["bundle_artifact_fingerprint"] is None and isinstance(
            fe.get("bundle_artifact_fingerprint"), Mapping
        ):
            evidence["bundle_artifact_fingerprint"] = dict(fe["bundle_artifact_fingerprint"])
        if evidence["checkpoint_fingerprints"] is None and isinstance(
            fe.get("checkpoint_fingerprints"), Mapping
        ):
            evidence["checkpoint_fingerprints"] = {
                str(k): dict(v)
                for k, v in fe["checkpoint_fingerprints"].items()
                if isinstance(k, str) and isinstance(v, Mapping)
            }

    # Determine checkpoint ownership (same semantics as _finished_failure_owns_checkpoint).
    evidence["owns_checkpoint"] = _finished_failure_owns_checkpoint(out, category)

    # Fallback failure timestamp from the result artifact mtime (never the old HF checkpoint mtime).
    if evidence["failed_at"] is None and sources:
        evidence["failed_at"] = max(mtime for _, _, mtime in sources)
    return evidence


def _finished_failure_owns_checkpoint(out: Path, category: str) -> bool:
    """Whether a resumed failed result in ``out`` reached checkpoint-consuming work and still owns its checkpoints."""
    if category not in _EVICTABLE_FAILURE_CATEGORIES:
        return False
    for name in ("retention.json", "build.json", "error.json"):
        path = out / name
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(data, Mapping):
            continue
        if name == "retention.json":
            fe = data.get("failure_evidence")
            if isinstance(fe, Mapping) and "checkpoint_touched" in fe:
                return bool(fe["checkpoint_touched"])
            continue
        if "checkpoint_touched" in data:
            return bool(data["checkpoint_touched"])
        if name == "build.json" and data.get("status") != "failed":
            continue
        if name == "build.json":
            return data.get("build_phase") not in ("family_dso_build", "ref_env_install")
        return True
    return (out / "report.json").is_file()


def _finished_result_mtime(out: Path) -> float | None:
    """Latest mtime of the completed result receipts in ``out`` (used to prevent an older resumed pass
    from clearing a newer failure entry in the shared retention ledgers)."""
    mtimes: list[float] = []
    for name in ("retention.json", "report.json", "build.json"):
        path = out / name
        if path.is_file():
            try:
                mtimes.append(path.stat().st_mtime)
            except OSError:
                continue
    return max(mtimes) if mtimes else None


def run_one(environment: Environment, model: dict[str, Any], out: Path) -> dict[str, Any]:
    """Build the bundle when missing, qualify, and apply the bundle retention policy. A previous run
    in ``out`` is set aside first."""
    started = time.time()
    configured_model = model
    model = copy.deepcopy(
        model
    )  # resolved build capacity must not mutate the caller's resume configuration
    set_aside(out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        gold_metrics.preflight_code_sandbox(model, environment.values, out)
    except gold_metrics.SandboxUnavailable as error:
        return _sandbox_blocked_result(environment, configured_model, out, started, error)
    limit, probe_error = _probe_capacity(environment, model)  # before any download or build
    if probe_error:
        record = {
            "profile": model["model"],
            "task": model.get("task"),
            "category": "error",
            "reason": probe_error,
            "bundle_built": False,
            "bundle_touched": False,
            "checkpoint_touched": False,
            "seconds": round(time.time() - started),
        }
        (out / "error.json").write_text(json.dumps(record, indent=2))
        return record
    if limit:
        return _blocked_result(
            environment, configured_model, out, started, "device_capacity", limit
        )
    bundle_policy, hf_policy = retention.policies(environment)
    record: dict[str, Any] = {"profile": model["model"], "task": model.get("task")}
    missing_dsos = _missing_family_dsos(environment, model)
    if missing_dsos:
        # Fail fast before run_key/reference_python, warm_selections, or prefetch can run.
        runtime_raw = environment.values.get("runtime_root")
        (out / RUN_KEY).write_text(_dso_run_key(environment, configured_model, missing_dsos) + "\n")
        build = {
            "status": "failed",
            "build_phase": "family_dso_build",
            "reason": (
                f"missing family runtime DSO for {model.get('family')}: "
                f"{', '.join(missing_dsos)} under {runtime_raw}"
            ),
            "preexisting": True,
            "bundle_built": False,
            "bundle_touched": False,
            "checkpoint_touched": False,
        }
        (out / "build.json").write_text(json.dumps({**record, **build}, indent=2))
        record.update(
            category="build-failed",
            build_phase="family_dso_build",
            reason=build["reason"],
            bundle_built=False,
            bundle_touched=False,
            checkpoint_touched=False,
        )
        cleanup = {
            "bundle_policy": bundle_policy,
            "hf_cache_policy": hf_policy,
            "temporary_files": retention.cleanup_temporary(environment, out, "build-failed"),
        }
        (out / "retention.json").write_text(json.dumps(cleanup, indent=2))
        record["temporary_files"] = cleanup["temporary_files"]
        record["seconds"] = round(time.time() - started)
        return record

    (out / RUN_KEY).write_text(run_key(environment, model) + "\n")
    has_bundle = bool(
        environment.values.get("bundle_root") and (model.get("candidate") or {}).get("bundle")
    )
    bundle_file = bundles.bundle_path(environment, model) if has_bundle else None
    bundle_preexisted = bundle_file.is_file() if bundle_file is not None else False
    pre_build_heavy = (
        retention.bundle_heavy_files(bundle_file.parent) if bundle_file is not None else {}
    )
    reached_build = False
    touched_checkpoints: set[str] = set()
    checkpoint_touched = False
    warm = ThreadPoolExecutor(max_workers=1)
    warm_aborted = False
    try:
        warm.submit(warm_selections, environment, model)  # CPU work while the GPU builds
        step = "ref_env_install"
        try:
            python = reference_python(environment, model)  # the family's requirements, as CI builds
            step = "asset_fetch"
            # Local model_directory candidates do not download or read HF hub checkpoints during build;
            # only claim repos whose prefetch subprocess actually launched (or after a custom prefetch succeeds).
            download_repos = bundles._downloads(model)
            if prefetch is bundles.prefetch:
                prefetched_repos: set[str] = set()
                prefetch_token = bundles._PREFETCH_TOUCHED.set(prefetched_repos)
                try:
                    prefetch(environment, model)  # outside the GPU lock the build takes
                finally:
                    bundles._PREFETCH_TOUCHED.reset(prefetch_token)
                    if prefetched_repos:
                        touched_checkpoints.update(prefetched_repos)
                        checkpoint_touched = True
            else:
                try:
                    prefetch(environment, model)  # outside the GPU lock the build takes
                except OSError:
                    raise
                if download_repos:
                    touched_checkpoints.update(download_repos)
                    checkpoint_touched = True
            step = "engine_build"
            reached_build = True
            build = bundles.ensure_bundle(environment, model, out, python)
        except Exception as error:  # noqa: BLE001 - recorded; a batch goes on with the next model
            reason = _error(error)
            build = {
                "status": "failed",
                "build_phase": bundles.classify_build_phase(reason, default=step),
                "reason": reason,
                "preexisting": bundle_preexisted,
                "checkpoint_touched": checkpoint_touched,
                "touched_checkpoints": sorted(touched_checkpoints),
            }
    except BaseException:
        warm_aborted = True
        bundles.abort_prefetch()
        warm.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if not warm_aborted:
            warm.shutdown(wait=True)
    post_build_fp = (
        retention.bundle_artifact_fingerprint(bundle_file.parent)
        if bundle_file is not None
        else {"heavy": {}, "receipts": {}}
    )
    post_build_heavy = post_build_fp["heavy"]
    created_or_replaced_heavy = sorted(
        rel for rel, meta in post_build_heavy.items() if pre_build_heavy.get(rel) != meta
    )
    bundle_built = build.get("status") == "built" or (
        reached_build and build.get("status") == "failed" and bool(created_or_replaced_heavy)
    )
    bundle_owned_files: list[str] | None = None
    if bundle_built:
        if (
            created_or_replaced_heavy
            and pre_build_heavy
            and len(created_or_replaced_heavy) < len(post_build_heavy)
        ):
            bundle_owned_files = created_or_replaced_heavy
        elif build.get("status") == "failed":
            bundle_owned_files = created_or_replaced_heavy
    bundle_touched = bundle_built or build.get("status") == "reused"
    record["bundle_built"] = bundle_built
    record["bundle_touched"] = bundle_touched
    record["checkpoint_touched"] = checkpoint_touched
    record["touched_checkpoints"] = sorted(touched_checkpoints)
    if bundle_owned_files is not None:
        record["bundle_owned_files"] = bundle_owned_files
    if post_build_heavy:
        record["bundle_artifact_fingerprint"] = post_build_fp
    if build["status"] == "failed":
        record["failed_at"] = time.time()
    (out / "build.json").write_text(json.dumps({**record, **build}, indent=2))
    if build["status"] == "failed":
        record.update(
            category="build-failed",
            build_phase=build.get("build_phase")
            or bundles.classify_build_phase(str(build.get("reason") or "")),
            reason=build.get("reason", ""),
        )
    else:
        # Clear any stale failed-bundle ledger entry before qualify() runs so a concurrent GPU worker
        # executing prune_failed_bundles() cannot evict this profile's active bundle mid-flight.
        active_bdir = _bundle_dir_rel(model)
        if active_bdir and environment.values.get("bundle_root"):
            retention.clear_failed_bundle(Path(environment["bundle_root"]), active_bdir)
        ref_cfg = model.get("reference") or {}
        if not ref_cfg.get("model_directory"):
            ref_repo = ref_cfg.get("model")
            if isinstance(ref_repo, str) and ref_repo in checkpoints(model):
                touched_checkpoints.add(ref_repo)
                checkpoint_touched = True
                record["checkpoint_touched"] = True
                record["touched_checkpoints"] = sorted(touched_checkpoints)
                (out / "build.json").write_text(json.dumps({**record, **build}, indent=2))
        try:
            with retention.track_touched_checkpoint_repos(touched_checkpoints):
                report = qualify(model, environment, out)
            if touched_checkpoints:
                record["checkpoint_touched"] = True
                record["touched_checkpoints"] = sorted(touched_checkpoints)
            verdict = report["verdict"]
            record.update(verdict)
            failure_phase = _classify_report_failure_phase(report)
            if failure_phase:
                record["failure_phase"] = failure_phase
        except gold_metrics.SandboxUnavailable as error:
            return _sandbox_blocked_result(environment, configured_model, out, started, error)
        except Exception as error:  # noqa: BLE001
            if touched_checkpoints:
                record["checkpoint_touched"] = True
                record["touched_checkpoints"] = sorted(touched_checkpoints)
            reason = _error(error)
            tb = traceback.format_exc()
            failure_phase = bundles.classify_build_phase(reason, tb, default=None)
            if failure_phase not in _FAILURE_PHASES:
                failure_phase = None
            record.update(
                category="error",
                reason=reason,
                failed_at=time.time(),
                **({"failure_phase": failure_phase} if failure_phase else {}),
            )
            (out / "error.json").write_text(json.dumps({**record, "traceback": tb}, indent=2))
        category = record["category"]
        if (
            category == "measured"
            and record.get("acc") == "pass"
            and record.get("perf") == "measured"
        ):
            category = "pass"
        if retention.should_delete_bundle(
            bundle_policy, category, built=build.get("status") == "built"
        ):
            record["bundle_deleted"] = retention.delete_bundle(environment, model)
    # Reconcile persisted failure ledgers after standalone `run` as well as campaign `run-all`
    # (clear_* is a no-op when no ledger entry exists and never creates files on unmanaged caches).
    if (
        record["category"] not in _EVICTABLE_FAILURE_CATEGORIES
        and record["category"] != "environment-blocked"
    ):
        bdir = _bundle_dir_rel(model)
        if bdir and environment.values.get("bundle_root"):
            bundle_root_path = Path(environment["bundle_root"])
            if build.get("status") == "built":
                retention.clear_failed_bundle(bundle_root_path, bdir)
            else:
                retention.clear_failed_bundle(bundle_root_path, bdir, profile=model["model"])
        if environment.values.get("hf_hub_cache"):
            hf_cache_path = Path(environment["hf_hub_cache"])
            for repo in checkpoints(model):
                retention.clear_failed_checkpoint(hf_cache_path, repo, profile=model["model"])
    category = record["category"]
    if category == "measured" and record.get("acc") == "pass" and record.get("perf") == "measured":
        category = "pass"
    if category in _EVICTABLE_FAILURE_CATEGORIES and "failed_at" not in record:
        record["failed_at"] = time.time()
    checkpoint_fps: dict[str, dict[str, Any]] = {}
    if (
        category in _EVICTABLE_FAILURE_CATEGORIES
        and touched_checkpoints
        and environment.values.get("hf_hub_cache")
    ):
        hf_cache_path = Path(environment["hf_hub_cache"])
        for repo in sorted(touched_checkpoints):
            fp = retention.checkpoint_artifact_fingerprint(hf_cache_path, repo)
            if fp is not None:
                checkpoint_fps[repo] = fp
        if checkpoint_fps:
            record["checkpoint_fingerprints"] = checkpoint_fps
    cleanup: dict[str, Any] = {
        "bundle_policy": bundle_policy,
        "hf_cache_policy": hf_policy,
        "temporary_files": retention.cleanup_temporary(environment, out, category),
    }
    if category in _EVICTABLE_FAILURE_CATEGORIES:
        cleanup["failure_evidence"] = {
            "category": category,
            "failed_at": record["failed_at"],
            "bundle_built": bundle_built,
            "bundle_touched": bundle_touched,
            "checkpoint_touched": checkpoint_touched,
            "touched_checkpoints": sorted(touched_checkpoints),
            **(
                {"bundle_owned_files": bundle_owned_files} if bundle_owned_files is not None else {}
            ),
            **({"bundle_artifact_fingerprint": post_build_fp} if post_build_heavy else {}),
            **({"checkpoint_fingerprints": checkpoint_fps} if checkpoint_fps else {}),
        }
    if not _IN_RUN_ALL.get():
        limits = retention.failed_limits(environment)
        manage_bundle_ledger = (
            bundle_policy != "retain"
            or limits["failed_bundle_budget_bytes"] is not None
            or limits["failed_bundle_ttl_seconds"] is not None
        )
        manage_hf_ledger = (
            hf_policy != "retain"
            or limits["failed_hf_budget_bytes"] is not None
            or limits["failed_hf_ttl_seconds"] is not None
        )
        bundle_root_path = (
            Path(environment["bundle_root"]) if environment.values.get("bundle_root") else None
        )
        hf_cache_path = (
            Path(environment["hf_hub_cache"]) if environment.values.get("hf_hub_cache") else None
        )
        protected_roots = [
            Path(environment.values[key])
            for key in ("reference_env_root", "bundle_root")
            if environment.values.get(key)
        ]
        bundle_protected_roots = (
            [Path(environment.values["reference_env_root"])]
            if environment.values.get("reference_env_root")
            else []
        )
        standalone_failed_bdirs: list[str] = []
        standalone_failed_owned: dict[str, list[str]] = {}
        standalone_failed_repos: list[str] = []
        if category in _EVICTABLE_FAILURE_CATEGORIES:
            rec_failed_at = record["failed_at"]
            bdir = _bundle_dir_rel(model)
            bundle_evictable = (
                bundle_built if bundle_policy == "delete_built_unless_error" else bundle_touched
            )
            if bdir and bundle_evictable:
                standalone_failed_bdirs.append(bdir)
                if bundle_owned_files is not None:
                    standalone_failed_owned[bdir] = list(bundle_owned_files)
                if bundle_root_path is not None and manage_bundle_ledger:
                    retention.record_failed_bundle(
                        bundle_root_path,
                        bdir,
                        profile=model["model"],
                        now=rec_failed_at,
                        owned_files=bundle_owned_files,
                        artifact_fingerprint=post_build_fp if post_build_heavy else None,
                        built=bundle_built,
                    )
            if touched_checkpoints and record.get("build_phase") != "family_dso_build":
                for repo in sorted(touched_checkpoints):
                    standalone_failed_repos.append(repo)
                    if hf_cache_path is not None and manage_hf_ledger:
                        retention.record_failed_checkpoint(
                            hf_cache_path,
                            repo,
                            profile=model["model"],
                            now=rec_failed_at,
                            artifact_fingerprint=checkpoint_fps.get(repo),
                        )
        if (
            bundle_root_path is not None
            and (
                limits["failed_bundle_budget_bytes"] is not None
                or limits["failed_bundle_ttl_seconds"] is not None
            )
            and (
                standalone_failed_bdirs
                or retention.has_failed_ledger_entries(
                    bundle_root_path, retention.FAILED_BUNDLES_LEDGER
                )
            )
        ):
            pruned_bundles = retention.prune_failed_bundles(
                bundle_root_path,
                standalone_failed_bdirs,
                budget_bytes=limits["failed_bundle_budget_bytes"],
                ttl_seconds=limits["failed_bundle_ttl_seconds"],
                protected_roots=bundle_protected_roots,
                owned_files=standalone_failed_owned or None,
                built_only=(bundle_policy == "delete_built_unless_error"),
            )
            if pruned_bundles["evicted"] or pruned_bundles["protected_skipped"]:
                cleanup.setdefault("failed_retention", {})["bundles"] = pruned_bundles
                record.setdefault("failed_retention", {})["bundles"] = pruned_bundles
        if (
            hf_policy == "delete_unused"
            and hf_cache_path is not None
            and (
                limits["failed_hf_budget_bytes"] is not None
                or limits["failed_hf_ttl_seconds"] is not None
            )
            and (
                standalone_failed_repos
                or retention.has_failed_ledger_entries(
                    hf_cache_path, retention.FAILED_CHECKPOINTS_LEDGER
                )
            )
        ):
            pruned_hf = retention.prune_failed_checkpoints(
                hf_cache_path,
                standalone_failed_repos,
                budget_bytes=limits["failed_hf_budget_bytes"],
                ttl_seconds=limits["failed_hf_ttl_seconds"],
                protected_roots=protected_roots,
            )
            if pruned_hf["evicted"] or pruned_hf["protected_skipped"]:
                cleanup.setdefault("failed_retention", {})["checkpoints"] = pruned_hf
                record.setdefault("failed_retention", {})["checkpoints"] = pruned_hf
    if "bundle_deleted" in record:
        cleanup["bundle"] = record["bundle_deleted"]
    (out / "retention.json").write_text(json.dumps(cleanup, indent=2))
    record["temporary_files"] = cleanup["temporary_files"]
    record["seconds"] = round(time.time() - started)
    return record


def order(models: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Profiles grouped by checkpoint (groups by their first profile name)."""
    return [model for group in _groups(models) for model in group]


def _groups(models: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    groups: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for model in models:
        groups[model["candidate"].get("checkpoint") or model["model"]].append(model)
    return sorted(
        (sorted(group, key=lambda m: m["model"]) for group in groups.values()),
        key=lambda group: group[0]["model"],
    )


def shard(models: Sequence[Mapping[str, Any]], index: int, count: int) -> list[Mapping[str, Any]]:
    """Checkpoint groups dealt round-robin: shard ``index`` of ``count`` (a group stays on one host)."""
    return [
        model
        for position, group in enumerate(_groups(models))
        if position % count == index
        for model in group
    ]


def _finished(out: Path, key: str | None = None) -> str | None:
    """Category of a final result in ``out`` (a verdict or a failed build) produced under ``key``, else None."""
    if key is not None:
        run_key_path = out / RUN_KEY
        try:
            if not run_key_path.is_file() or run_key_path.read_text().strip() != key:
                return None
        except OSError:
            return None
    report, build = out / "report.json", out / "build.json"
    if report.is_file():
        try:
            data = json.loads(report.read_text())
        except (OSError, ValueError):
            return None
        if isinstance(data, Mapping):
            verdict = data.get("verdict")
            if isinstance(verdict, Mapping) and isinstance(verdict.get("category"), str):
                return verdict["category"]
        return None
    if build.is_file():
        try:
            data = json.loads(build.read_text())
        except (OSError, ValueError):
            return None
        if isinstance(data, Mapping) and data.get("status") == "failed":
            return "build-failed"
    error = out / "error.json"
    if error.is_file():
        try:
            data = json.loads(error.read_text())
        except (OSError, ValueError):
            return None
        if isinstance(data, Mapping) and data.get("category") == "environment-blocked":
            return "environment-blocked"
    return None


def run_all(
    environment: Environment,
    models: Sequence[dict[str, Any]],
    out_root: Path,
    *,
    rerun: bool = False,
    prefetch_next: bool = True,
    keep_order: bool = False,
) -> list[dict[str, Any]]:
    """Each profile in turn (grouped by checkpoint, or in the given order with ``keep_order``: an assignment's);
    campaign.jsonl records the host, start time, and outcome of each."""
    bundle_policy, hf_policy = retention.policies(environment)
    limits = retention.failed_limits(environment)
    manage_bundle_ledger = (
        bundle_policy != "retain"
        or limits["failed_bundle_budget_bytes"] is not None
        or limits["failed_bundle_ttl_seconds"] is not None
    )
    manage_hf_ledger = (
        hf_policy != "retain"
        or limits["failed_hf_budget_bytes"] is not None
        or limits["failed_hf_ttl_seconds"] is not None
    )
    protected_roots = [
        Path(environment.values[key])
        for key in ("reference_env_root", "bundle_root")
        if environment.values.get(key)
    ]
    bundle_protected_roots = (
        [Path(environment.values["reference_env_root"])]
        if environment.values.get("reference_env_root")
        else []
    )
    bundle_root_path = (
        Path(environment["bundle_root"]) if environment.values.get("bundle_root") else None
    )
    hf_cache_path = (
        Path(environment["hf_hub_cache"]) if environment.values.get("hf_hub_cache") else None
    )
    ordered = list(models) if keep_order else order(models)
    remaining = collections.Counter(
        repo for model in ordered for repo in (checkpoints(model) | set(bundles._downloads(model)))
    )
    failed_checkpoints: set[str] = set()
    failed_checkpoint_profiles: dict[str, set[str]] = {}
    failed_checkpoint_fingerprints: dict[str, dict[str, Any]] = {}
    failed_bundle_dirs: set[str] = set()
    failed_bundle_profiles: dict[str, set[str]] = {}
    failed_bundle_owned_files: dict[str, set[str]] = {}
    failed_bundle_fingerprints: dict[str, dict[str, Any]] = {}
    out_root.mkdir(parents=True, exist_ok=True)
    records = []
    downloads = ThreadPoolExecutor(max_workers=1)
    downloads_aborted = False
    try:
        with open(out_root / "campaign.jsonl", "a") as log:
            for index, model in enumerate(ordered):
                profile, out = model["model"], out_root / model["model"]
                if prefetch_next and index + 1 < len(ordered):
                    following = ordered[index + 1]
                    try:
                        gold_metrics.preflight_code_sandbox(
                            following, environment.values, out_root / following["model"]
                        )
                    except gold_metrics.SandboxUnavailable:
                        # Note (Jiaxin Deng): run_one records the blocked profile without speculative weight downloads.
                        pass
                    else:
                        if not any(
                            _probe_capacity(environment, following)
                        ) and not _missing_family_dsos(environment, following):
                            downloads.submit(prefetch, environment, following)
                started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                finished = None
                if out.is_dir():
                    key = None
                    try:
                        gold_metrics.preflight_code_sandbox(model, environment.values, out)
                    except gold_metrics.SandboxUnavailable as error:
                        key = _sandbox_run_key(environment, model, out, str(error))
                    else:
                        limit, probe_error = _probe_capacity(environment, model)
                        if (
                            not probe_error
                        ):  # a failed probe leaves the profile unfinished: run_one records it
                            missing_dsos = (
                                _missing_family_dsos(environment, model) if not limit else []
                            )
                            key = (
                                _sandbox_run_key(environment, model, out, limit, "device_capacity")
                                if limit
                                else _dso_run_key(environment, model, missing_dsos)
                                if missing_dsos
                                else run_key(environment, model)
                            )
                    finished = _finished(out, key) if key else None
                if finished and not rerun:
                    record = {"profile": profile, "status": "skipped", "category": finished}
                else:
                    set_aside(out)
                    in_run_all_token = _IN_RUN_ALL.set(True)
                    try:
                        record = run_one(environment, model, out)
                    finally:
                        _IN_RUN_ALL.reset(in_run_all_token)
                category = record["category"]
                bdir = _bundle_dir_rel(model)
                if record.get("status") == "skipped":
                    if category in _EVICTABLE_FAILURE_CATEGORIES:
                        ev = _finished_failure_evidence(out, category)
                        ev_failed_at = ev.get("failed_at")
                        ev_cp_fps = ev.get("checkpoint_fingerprints") or {}
                        ev_touched_repos = ev.get("touched_checkpoints")
                        if ev["owns_checkpoint"]:
                            repos_to_check = (
                                [r for r in ev_touched_repos if r in checkpoints(model)]
                                if isinstance(ev_touched_repos, list)
                                else list(checkpoints(model))
                            )
                            for repo in repos_to_check:
                                ev_cp_fp = (
                                    ev_cp_fps.get(repo) if isinstance(ev_cp_fps, Mapping) else None
                                )
                                cp_matches_disk = True
                                if hf_cache_path is not None:
                                    if ev_cp_fp is not None:
                                        cp_matches_disk = retention.checkpoint_fingerprint_matches(
                                            hf_cache_path, repo, ev_cp_fp
                                        )
                                    elif ev_failed_at is not None:
                                        repo_dir = hf_cache_path / (
                                            "models--" + repo.replace("/", "--")
                                        )
                                        if repo_dir.is_dir() and not repo_dir.is_symlink():
                                            _, latest_mtime = retention._dir_size_and_mtime(
                                                repo_dir
                                            )
                                            if latest_mtime > float(ev_failed_at):
                                                cp_matches_disk = False
                                        else:
                                            cp_matches_disk = False
                                    else:
                                        cp_matches_disk = False
                                if not cp_matches_disk:
                                    continue
                                failed_checkpoints.add(repo)
                                failed_checkpoint_profiles.setdefault(repo, set()).add(profile)
                                if ev_cp_fp is not None:
                                    failed_checkpoint_fingerprints[repo] = dict(ev_cp_fp)
                                elif hf_cache_path is not None:
                                    cur_cp_fp = retention.checkpoint_artifact_fingerprint(
                                        hf_cache_path, repo
                                    )
                                    if cur_cp_fp is not None:
                                        failed_checkpoint_fingerprints[repo] = cur_cp_fp
                                if hf_cache_path is not None and manage_hf_ledger:
                                    retention.record_failed_checkpoint(
                                        hf_cache_path,
                                        repo,
                                        profile=profile,
                                        now=ev_failed_at,
                                        artifact_fingerprint=ev_cp_fp,
                                        preserve_existing=True,
                                    )
                        ev_bundle_built = ev.get("bundle_built")
                        ev_bundle_touched = ev.get("bundle_touched")
                        bundle_evictable = (
                            (
                                ev_bundle_built is True
                                if ev_bundle_built is not None
                                else ev_bundle_touched is True
                            )
                            if bundle_policy == "delete_built_unless_error"
                            else ev_bundle_touched is not False
                        )
                        if bdir and bundle_evictable:
                            ev_owned = ev.get("bundle_owned_files")
                            ev_fp = ev.get("bundle_artifact_fingerprint")
                            matches_disk = True
                            if bundle_root_path is not None:
                                resolved_bdir = bundle_root_path / bdir
                                if ev_fp is not None:
                                    matches_disk = retention.bundle_fingerprint_matches(
                                        resolved_bdir, ev_fp, owned_files=ev_owned
                                    )
                                elif ev_failed_at is not None:
                                    if resolved_bdir.is_dir() and not resolved_bdir.is_symlink():
                                        _, latest_mtime = retention._dir_size_and_mtime(
                                            resolved_bdir
                                        )
                                        if latest_mtime > float(ev_failed_at):
                                            matches_disk = False
                                    else:
                                        matches_disk = False
                                else:
                                    matches_disk = False
                            if matches_disk:
                                failed_bundle_dirs.add(bdir)
                                failed_bundle_profiles.setdefault(bdir, set()).add(profile)
                                if ev_owned is not None:
                                    failed_bundle_owned_files.setdefault(bdir, set()).update(
                                        ev_owned
                                    )
                                if ev_fp is not None:
                                    failed_bundle_fingerprints[bdir] = dict(ev_fp)
                                elif bundle_root_path is not None:
                                    cur_bfp = retention.bundle_artifact_fingerprint(
                                        bundle_root_path / bdir
                                    )
                                    if cur_bfp["heavy"]:
                                        failed_bundle_fingerprints[bdir] = cur_bfp
                                if bundle_root_path is not None and manage_bundle_ledger:
                                    retention.record_failed_bundle(
                                        bundle_root_path,
                                        bdir,
                                        profile=profile,
                                        now=ev_failed_at,
                                        owned_files=ev_owned,
                                        artifact_fingerprint=ev_fp,
                                        built=ev_bundle_built
                                        if ev_bundle_built is not None
                                        else None,
                                        preserve_existing=True,
                                    )
                    elif category != "environment-blocked":
                        # A resumed passing run may have crashed after writing report.json and before
                        # clearing the failure ledger; reconcile both memory and ledgers on resume,
                        # but never let an older skipped pass erase a newer failure for the same profile.
                        pass_mtime = _finished_result_mtime(out)
                        if bdir:
                            cleared_b = True
                            if bundle_root_path is not None:
                                if pass_mtime is None:
                                    cleared_b = False
                                else:
                                    cleared_b = retention.clear_failed_bundle(
                                        bundle_root_path,
                                        bdir,
                                        profile=profile,
                                        cleared_at=pass_mtime,
                                    )
                            if cleared_b:
                                remaining_b = failed_bundle_profiles.get(bdir)
                                if remaining_b is not None:
                                    remaining_b.discard(profile)
                                    if not remaining_b:
                                        failed_bundle_profiles.pop(bdir, None)
                                        failed_bundle_owned_files.pop(bdir, None)
                                        failed_bundle_fingerprints.pop(bdir, None)
                                        failed_bundle_dirs.discard(bdir)
                        for repo in checkpoints(model):
                            cleared_c = True
                            if hf_cache_path is not None:
                                if pass_mtime is None:
                                    cleared_c = False
                                else:
                                    cleared_c = retention.clear_failed_checkpoint(
                                        hf_cache_path, repo, profile=profile, cleared_at=pass_mtime
                                    )
                            if cleared_c:
                                remaining_c = failed_checkpoint_profiles.get(repo)
                                if remaining_c is not None:
                                    remaining_c.discard(profile)
                                    if not remaining_c:
                                        failed_checkpoint_profiles.pop(repo, None)
                                        failed_checkpoint_fingerprints.pop(repo, None)
                                        failed_checkpoints.discard(repo)
                else:
                    if category in _EVICTABLE_FAILURE_CATEGORIES:
                        rec_failed_at = record.get("failed_at")
                        rec_cp_fps = record.get("checkpoint_fingerprints") or {}
                        rec_touched_repos = record.get("touched_checkpoints")
                        checkpoint_evictable = (
                            record.get("checkpoint_touched") is not False
                            and record.get("build_phase") != "family_dso_build"
                        )
                        if checkpoint_evictable:
                            repos_to_record = (
                                [r for r in rec_touched_repos if r in checkpoints(model)]
                                if isinstance(rec_touched_repos, list)
                                else list(checkpoints(model))
                            )
                            for repo in repos_to_record:
                                failed_checkpoints.add(repo)
                                failed_checkpoint_profiles.setdefault(repo, set()).add(profile)
                                rec_repo_fp = (
                                    rec_cp_fps.get(repo)
                                    if isinstance(rec_cp_fps, Mapping)
                                    else None
                                )
                                if isinstance(rec_repo_fp, Mapping):
                                    failed_checkpoint_fingerprints[repo] = dict(rec_repo_fp)
                                elif hf_cache_path is not None:
                                    cur_cp_fp = retention.checkpoint_artifact_fingerprint(
                                        hf_cache_path, repo
                                    )
                                    if cur_cp_fp is not None:
                                        failed_checkpoint_fingerprints[repo] = cur_cp_fp
                                if hf_cache_path is not None and manage_hf_ledger:
                                    retention.record_failed_checkpoint(
                                        hf_cache_path,
                                        repo,
                                        profile=profile,
                                        now=rec_failed_at,
                                        artifact_fingerprint=rec_repo_fp,
                                    )
                        bundle_evictable = (
                            (
                                record.get("bundle_built") is True
                                if "bundle_built" in record
                                else record.get("bundle_touched") is True
                            )
                            if bundle_policy == "delete_built_unless_error"
                            else record.get("bundle_touched") is not False
                        )
                        if bdir and bundle_evictable:
                            rec_owned = record.get("bundle_owned_files")
                            rec_fp = record.get("bundle_artifact_fingerprint")
                            failed_bundle_dirs.add(bdir)
                            failed_bundle_profiles.setdefault(bdir, set()).add(profile)
                            if isinstance(rec_owned, list):
                                failed_bundle_owned_files.setdefault(bdir, set()).update(rec_owned)
                            if isinstance(rec_fp, Mapping):
                                failed_bundle_fingerprints[bdir] = dict(rec_fp)
                            elif bundle_root_path is not None:
                                cur_bfp = retention.bundle_artifact_fingerprint(
                                    bundle_root_path / bdir
                                )
                                if cur_bfp["heavy"]:
                                    failed_bundle_fingerprints[bdir] = cur_bfp
                            if bundle_root_path is not None and manage_bundle_ledger:
                                retention.record_failed_bundle(
                                    bundle_root_path,
                                    bdir,
                                    profile=profile,
                                    now=rec_failed_at,
                                    owned_files=rec_owned if isinstance(rec_owned, list) else None,
                                    artifact_fingerprint=rec_fp
                                    if isinstance(rec_fp, Mapping)
                                    else None,
                                    built=bool(record.get("bundle_built")),
                                )
                    elif category != "environment-blocked":
                        if bdir:
                            if record.get("bundle_built") is True:
                                failed_bundle_profiles.pop(bdir, None)
                                failed_bundle_owned_files.pop(bdir, None)
                                failed_bundle_fingerprints.pop(bdir, None)
                                failed_bundle_dirs.discard(bdir)
                                if bundle_root_path is not None:
                                    retention.clear_failed_bundle(bundle_root_path, bdir)
                            else:
                                remaining_b = failed_bundle_profiles.get(bdir)
                                if remaining_b is not None:
                                    remaining_b.discard(profile)
                                    if not remaining_b:
                                        failed_bundle_profiles.pop(bdir, None)
                                        failed_bundle_owned_files.pop(bdir, None)
                                        failed_bundle_fingerprints.pop(bdir, None)
                                        failed_bundle_dirs.discard(bdir)
                                if bundle_root_path is not None:
                                    retention.clear_failed_bundle(
                                        bundle_root_path, bdir, profile=profile
                                    )
                        for repo in checkpoints(model):
                            remaining_c = failed_checkpoint_profiles.get(repo)
                            if remaining_c is not None:
                                remaining_c.discard(profile)
                                if not remaining_c:
                                    failed_checkpoint_profiles.pop(repo, None)
                                    failed_checkpoint_fingerprints.pop(repo, None)
                                    failed_checkpoints.discard(repo)
                            if hf_cache_path is not None:
                                retention.clear_failed_checkpoint(
                                    hf_cache_path, repo, profile=profile
                                )
                # Drop any in-memory failed bundle/checkpoint entries whose on-disk artifact has been
                # replaced or updated by a subsequent profile so stale in-memory sets never bypass identity checks.
                if bundle_root_path is not None:
                    for stale_bdir in list(failed_bundle_dirs):
                        fp = failed_bundle_fingerprints.get(stale_bdir)
                        if fp is not None and not retention.bundle_fingerprint_matches(
                            bundle_root_path / stale_bdir,
                            fp,
                            owned_files=sorted(failed_bundle_owned_files[stale_bdir])
                            if stale_bdir in failed_bundle_owned_files
                            else None,
                        ):
                            failed_bundle_dirs.discard(stale_bdir)
                            failed_bundle_profiles.pop(stale_bdir, None)
                            failed_bundle_owned_files.pop(stale_bdir, None)
                            failed_bundle_fingerprints.pop(stale_bdir, None)
                if hf_cache_path is not None:
                    for stale_repo in list(failed_checkpoints):
                        fp = failed_checkpoint_fingerprints.get(stale_repo)
                        if fp is not None and not retention.checkpoint_fingerprint_matches(
                            hf_cache_path, stale_repo, fp
                        ):
                            failed_checkpoints.discard(stale_repo)
                            failed_checkpoint_profiles.pop(stale_repo, None)
                            failed_checkpoint_fingerprints.pop(stale_repo, None)
                for repo in sorted(checkpoints(model) | set(bundles._downloads(model))):
                    remaining[repo] -= 1
                    if (
                        remaining[repo] == 0
                        and hf_policy == "delete_unused"
                        and repo not in failed_checkpoints
                        and not (
                            hf_cache_path is not None
                            and retention.is_failed_checkpoint(hf_cache_path, repo)
                        )
                        and category not in _EVICTABLE_FAILURE_CATEGORIES
                        and category != "environment-blocked"
                    ):
                        receipt = (
                            retention.delete_checkpoint(
                                Path(environment["hf_hub_cache"]),
                                repo,
                                protected_roots=protected_roots,
                            )
                            if protected_roots
                            else retention.delete_checkpoint(
                                Path(environment["hf_hub_cache"]), repo
                            )
                        )
                        record.setdefault("checkpoints_deleted", []).append(receipt)
                active_bundle_dirs = [
                    later_bdir
                    for later in ordered[index + 1 :]
                    if (later_bdir := _bundle_dir_rel(later))
                ]
                active_repos = [repo for repo, count in remaining.items() if count > 0]
                if (
                    bundle_root_path is not None
                    and (
                        limits["failed_bundle_budget_bytes"] is not None
                        or limits["failed_bundle_ttl_seconds"] is not None
                    )
                    and (
                        failed_bundle_dirs
                        or retention.has_failed_ledger_entries(
                            bundle_root_path, retention.FAILED_BUNDLES_LEDGER
                        )
                    )
                ):
                    pruned_bundles = retention.prune_failed_bundles(
                        bundle_root_path,
                        sorted(failed_bundle_dirs),
                        budget_bytes=limits["failed_bundle_budget_bytes"],
                        ttl_seconds=limits["failed_bundle_ttl_seconds"],
                        protected_roots=bundle_protected_roots,
                        active_bundles=active_bundle_dirs,
                        owned_files={k: sorted(v) for k, v in failed_bundle_owned_files.items()},
                        built_only=(bundle_policy == "delete_built_unless_error"),
                    )
                    if pruned_bundles["evicted"] or pruned_bundles["protected_skipped"]:
                        record.setdefault("failed_retention", {})["bundles"] = pruned_bundles
                if (
                    hf_policy == "delete_unused"
                    and hf_cache_path is not None
                    and (
                        limits["failed_hf_budget_bytes"] is not None
                        or limits["failed_hf_ttl_seconds"] is not None
                    )
                    and (
                        failed_checkpoints
                        or retention.has_failed_ledger_entries(
                            hf_cache_path, retention.FAILED_CHECKPOINTS_LEDGER
                        )
                    )
                ):
                    pruned_hf = retention.prune_failed_checkpoints(
                        hf_cache_path,
                        sorted(failed_checkpoints),
                        budget_bytes=limits["failed_hf_budget_bytes"],
                        ttl_seconds=limits["failed_hf_ttl_seconds"],
                        protected_roots=protected_roots,
                        active_repos=active_repos,
                    )
                    if pruned_hf["evicted"] or pruned_hf["protected_skipped"]:
                        record.setdefault("failed_retention", {})["checkpoints"] = pruned_hf
                record = {
                    **record,
                    "host": socket.gethostname(),
                    "position": index + 1,
                    "started_at": started_at,
                }
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)
                records.append(record)
    except BaseException:
        downloads_aborted = True
        bundles.abort_prefetch()
        downloads.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if not downloads_aborted:
            downloads.shutdown(wait=True)
    return records


CATEGORIES = (
    "error",
    "environment-blocked",
    "config-error",
    "build-failed",
    "not-run",
    "acc-issue",
    "not-covered",
    "acc-inconclusive",
    "not-comparable",
    "perf-issue",
    "perf-inconclusive",
    "measured",
    "pass",
    "excluded",
    "smoke-fail",
    "smoke-pass",
)
EXCLUSIONS = "excluded.json"
PLAN = "plan.json"
HARNESS_FAILURES = ("error", "environment-blocked", "build-failed")


def write_plan(
    out_root: Path,
    selected: Sequence[str],
    config_errors: Sequence[Mapping[str, Any]],
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Record every profile a batch must report, so a missing result shows as ``not-run`` (with ``extra``: the
    host, the assignment's digest, and the campaign inputs of a multi-host run)."""
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / PLAN).write_text(
        json.dumps(
            {"selected": list(selected), "config_errors": list(config_errors), **dict(extra or {})},
            indent=2,
        )
        + "\n"
    )


def exit_code(
    records: Sequence[Mapping[str, Any]],
    config_errors: Sequence[Mapping[str, Any]],
    smoke: bool = False,
) -> int:
    """2 when profiles could not be configured, 1 when a run failed in the harness (error, build; in smoke
    mode any model short of smoke-pass), 0 otherwise (qualification outcomes such as acc-issue are
    results, not failures)."""
    if config_errors:
        return 2
    if smoke:
        return (
            0
            if records and all(record.get("category") == "smoke-pass" for record in records)
            else 1
        )
    return 1 if any(record.get("category") in HARNESS_FAILURES for record in records) else 0


def write_exclusions(out_root: Path, excluded: Sequence[Mapping[str, Any]]) -> None:
    """Audit the profiles the run leaves out (``selection``: each with its reason and source), outside result
    statistics."""
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / EXCLUSIONS).write_text(json.dumps(list(excluded), indent=2) + "\n")


def _precision(report: Mapping[str, Any], directory: Path) -> dict[str, str | None]:
    """Each side's precision: TRTMC's from the bundle the run built, the native model's as timed (else as it
    answered the benchmarks)."""
    model = directory / "model.json"
    trtmc = (
        (json.loads(model.read_text()).get("candidate") or {}).get("precision")
        if model.is_file()
        else None
    )
    native = next(
        (
            precision
            for precision in [
                *(
                    (item.get("reference") or {}).get("precision")
                    for item in report.get("performance", [])
                ),
                *(
                    (item.get("native") or {}).get("precision")
                    for item in report.get("accuracy", [])
                ),
            ]
            if precision
        ),
        None,
    )
    return {"trtmc": trtmc, "native": native}


def _row(directory: Path) -> dict[str, Any] | None:
    """The result in a profile directory; ``time`` is when that run started (re-judging rewrites reports,
    so a report's own start time, else the file time)."""
    for name in ("report.json", "build.json", "error.json"):
        path = directory / name
        if not path.is_file():
            continue
        value = (
            normalized_report(json.loads(path.read_text()))
            if name == "report.json"
            else json.loads(path.read_text())
        )
        if name == "report.json":
            failure_phase = value.get("failure_phase") or _classify_report_failure_phase(value)
            row = {
                "task": value.get("task"),
                "category": value["verdict"]["category"],
                "precision": _precision(value, directory),
                "directory": str(directory),
                "repro": value.get("repro"),
                "service_metrics": value.get("service_metrics"),
                "aiperf_metrics": value.get("aiperf_metrics", []),
                "performance_source": value.get("performance_source"),
                "time": float(value.get("started") or path.stat().st_mtime),
                "accuracy": value.get("accuracy", []),
                "perf": value.get("performance", []),
                "backend": (value.get("reference") or {}).get("backend", ""),
                "notes": "; ".join(
                    [
                        *([f"coverage: {value['coverage']}"] if value.get("coverage") else []),
                        *(f"{key}: {text[:100]}" for key, text in value.get("errors", {}).items()),
                    ]
                ),
            }
            if failure_phase:
                row["failure_phase"] = failure_phase
            return row
        if name == "build.json" and value.get("status") != "failed":
            continue
        category = (
            "build-failed"
            if name == "build.json"
            else "environment-blocked"
            if value.get("category") == "environment-blocked"
            else "error"
        )
        row = {
            "task": value.get("task"),
            "category": category,
            "directory": str(directory),
            "repro": value.get("repro"),
            "time": path.stat().st_mtime,
            "accuracy": [],
            "perf": [],
            "backend": "",
            "notes": value.get("reason", ""),
        }
        if category == "build-failed" and value.get("build_phase"):
            row["build_phase"] = value["build_phase"]
        elif value.get("failure_phase"):
            row["failure_phase"] = value["failure_phase"]
        return row
    return None


NO_NATIVE_MODE = "—"
FELL_BACK = "eager (compile failed)"


def native_mode(row: Mapping[str, Any]) -> str:
    """The native mode that answered a profile: ``compile``, ``eager`` (configured, or pinned), ``eager (compile
    failed)`` where eager replaced a failed torch.compile, ``compile, eager`` when the evidence mixes them, or
    ``—``."""
    # An entry that errored records the mode it would have run; only evidence names the mode that answered.
    accuracy = [
        item.get("native") or {}
        for item in row.get("accuracy", [])
        if item.get("status") != "error"
    ]
    perf = [
        item
        for item in row.get("perf", [])
        if item.get("light") != "n/a" and (item.get("reference") or {}).get("p50_ms") is not None
    ]  # a native side that timed requests
    modes = {str(item["mode"]) for item in accuracy if item.get("mode")}
    modes |= {
        mode for item in perf for mode in str(item.get("reference_mode") or "").split("+") if mode
    }
    fell_back = any(item.get("compile_fallback") for item in accuracy) or any(
        item.get("compile_fallback") or item.get("configured_mode") for item in perf
    )
    if not modes:
        return NO_NATIVE_MODE
    if fell_back and modes == {"eager"}:
        return FELL_BACK
    return ", ".join(sorted(modes)) + (" (a compile failed)" if fell_back else "")


def native_mode_counts(rows: Mapping[str, Mapping[str, Any]]) -> str:
    """``compile 160, eager 48, ...``: how many profiles each native mode answered."""
    counts = collections.Counter(native_mode(row) for row in rows.values())
    return ", ".join(f"{mode} {count}" for mode, count in counts.most_common())


def _accuracy_text(items: Sequence[Mapping[str, Any]]) -> str:
    return "; ".join(acc_value(item) for item in items if not item.get("informational"))


def ms(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return (
        f"{value:.0f} ms"
        if value >= 100
        else f"{value:.1f} ms"
        if value >= 1
        else f"{value:.3f} ms"
    )


def measurement_note(item: Mapping[str, Any]) -> str:
    """Surface workload and coverage limits beside the summary's task-call timings."""
    if item.get("kind") != "natural_dataset":
        return ""
    notes = []
    pairs = item.get("pairs", 0)
    unmatched = pairs - item.get("matched_pairs", 0)
    if unmatched > 0:
        notes.append(f"work differs or is unknown on {unmatched}/{pairs} pairs")
    if (
        item.get("measurement_status") in ("partial", "unavailable")
        or item.get("complete") is False
    ):
        notes.extend(
            f"{label} {side.get('valid_requests', 0)}/{side.get('requests', 0)} timed"
            for label, side in (
                ("Native", item.get("reference") or {}),
                ("TRTMC", item.get("candidate") or {}),
            )
        )
    return "; ".join(notes)


def _native(item: Mapping[str, Any]) -> str:
    """``native``, with the mode that answered (compile or eager) unless the request label already names it."""
    mode = item.get("reference_mode")
    return f"native {mode}" if mode and item.get("request") else "native"


def _perf_text(profile: str, items: Sequence[Mapping[str, Any]]) -> str:
    return "; ".join(
        f"{request_label(profile, item)}: TRTMC {ms((item.get('candidate') or {}).get('p50_ms'))} · "
        f"{_native(item)} {ms((item.get('reference') or {}).get('p50_ms'))}"
        + (" per audio second" if (item.get("candidate") or {}).get("unit") else "")
        + (f" ({note})" if (note := measurement_note(item)) else "")
        for item in items
    )


# The owner's four results, worst first: White, no valid comparison (no verdict: an error or a failed build; or the
# comparison does not apply: a Task without an Acc check, historical fixed timings that
# cannot be compared); Red, Acc or Perf worse than the native model beyond its margin; Yellow, Perf about equal
# (counts as a pass) or an Acc difference not shown either way; Green, a pass.
SIGNALS = ("white", "red", "yellow", "green")
SIGNAL_NAMES = {"white": "White", "red": "Red", "yellow": "Yellow", "green": "Green"}
NO_VERDICT = {
    "error",
    "environment-blocked",
    "config-error",
    "build-failed",
    "not-run",
    "excluded",
    "smoke-fail",
}
NOT_COMPARED = {"not-comparable", "not-covered"}


def reported_perf(row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Quality-dataset timings for new runs; original fixed gates for historical reports."""
    datasets = [item for item in row.get("perf", []) if item.get("kind") == "natural_dataset"]
    if row.get("performance_source") == "quality":
        return datasets
    return [
        item
        for item in row.get("perf", [])
        if "near-capacity" not in str(item.get("request") or "") and qualifying(item)
    ]


def request_label(profile: str, item: Mapping[str, Any]) -> str:
    """A timed request named without its model (``catalog``, ``catalog-en``)."""
    name = str(item.get("request") or item.get("reference_mode") or "")
    name = name[len(profile) + 1 :] if name.startswith(profile + "-") else name
    stem, separator, preset_count = name.rpartition("-")
    mine, theirs = item.get("candidate") or {}, item.get("reference") or {}
    count = mine.get("requests")
    if (
        item.get("kind") == "natural_dataset"
        and separator
        and preset_count.isdecimal()
        and count is not None
        and count == theirs.get("requests")
        and count != int(preset_count)
    ):
        return f"{stem} ({count} requests)"
    return name


def _judged(row: Mapping[str, Any], status: str) -> list[Mapping[str, Any]]:
    return [
        item
        for item in row.get("accuracy", [])
        if item.get("status") == status and not item.get("informational")
    ]


def signal(row: Mapping[str, Any]) -> str:
    """The row's result among ``SIGNALS``."""
    category = row["category"]
    if category in NO_VERDICT:
        return "white"
    perf = reported_perf(row)
    lights = [item.get("light") for item in perf]
    if category == "acc-issue" or _judged(row, "fail") or "red" in lights:
        return "red"
    if (
        category in NOT_COMPARED
        or "white" in lights
        or (category == "perf-inconclusive" and not perf)
    ):
        return "white"
    if category == "acc-inconclusive" or "yellow" in lights:
        return "yellow"
    return "green"


def is_pass(row: Mapping[str, Any]) -> bool:
    """An inconclusive accuracy test is a Yellow result, not an accepted conversion."""
    return (
        signal(row) in ("green", "yellow")
        and row["category"] != "acc-inconclusive"
        and not _judged(row, "inconclusive")
    )


def signal_reason(profile: str, row: Mapping[str, Any]) -> str:
    """Why the row is not Green, in one plain sentence per benchmark or request."""
    result, perf = signal(row), reported_perf(row)
    if result == "green":
        return plain(row.get("notes", ""))[:300]
    if row["category"] in NO_VERDICT:
        errors = [
            str(item.get("error") or "; ".join(item.get("reasons", [])))
            for item in _judged(row, "error")
        ]
        return plain(
            next((text for text in [row.get("notes", ""), *errors] if text), row["category"])
        )[:300]
    parts: list[str] = []
    if result == "red":
        for item in _judged(row, "fail"):
            why = (
                "TRTMC worse than native beyond the margin"
                if "trtmc_score" in (item.get("metrics") or {})
                else "; ".join(item.get("reasons", [])) or "failed"
            )
            parts.append(
                f"{item['suite']}: {why}"
                + "".join(f" ({plain(note)})" for note in item.get("notes", []))
            )
        parts += [
            f"{request_label(profile, item)}: TRTMC slower than native"
            for item in perf
            if item.get("light") == "red"
        ]
    elif result == "white":
        parts += [
            f"{item['suite']}: {plain('; '.join(item.get('reasons', [])))}"
            for status in ("not-comparable", "not-covered")
            for item in _judged(row, status)
        ]
        parts += [
            f"{request_label(profile, item)}: timings not comparable ({plain((item.get('reasons') or [''])[0])})"
            for item in perf
            if item.get("light") == "white"
        ]
    else:
        parts += [
            f"{item['suite']}: difference not shown either way"
            for item in _judged(row, "inconclusive")
        ]
        parts += [
            f"{request_label(profile, item)}: TRTMC about equal to native"
            for item in perf
            if item.get("light") == "yellow"
        ]
    notes = plain(row.get("notes", ""))  # coverage, a regression against a baseline
    return "; ".join(part for part in [*parts, notes] if part)[:400] or row["category"]


def run_context(roots: Sequence[Path]) -> str:
    """Which run the roots hold: each host's assignment and campaign inputs (``plan.json``), and when its first
    and last results started. Dynamic-queue fragment roots sharing a host, assignment, and campaign-inputs digest
    are collapsed into one summary entry per host instead of repeating one entry per fragment."""
    import datetime
    import hashlib

    from .split import required_inputs

    def day(stamp: float) -> str:
        return datetime.datetime.fromtimestamp(stamp, datetime.timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC"
        )

    entries: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for root in roots:
        plan = json.loads((root / PLAN).read_text()) if (root / PLAN).is_file() else {}
        times = [
            row["time"] for row in (_row(path) for path in root.iterdir() if path.is_dir()) if row
        ]
        inputs = plan.get("inputs")
        digest = (
            hashlib.sha256(
                json.dumps(required_inputs(inputs), sort_keys=True).encode()
            ).hexdigest()[:12]
            if inputs
            else ""
        )
        host = str(plan.get("host") or "-")
        assignment = str(plan["assignment"])[:12] if plan.get("assignment") else ""
        fragment = str(plan.get("fragment") or "")
        if fragment:
            key = (host, assignment, digest)
            bucket = grouped.get(key)
            if bucket is None:
                bucket = {
                    "kind": "fragments",
                    "host": host,
                    "assignment": assignment,
                    "digest": digest,
                    "roots": [root.name],
                    "fragments": [fragment],
                    "times": list(times),
                }
                grouped[key] = bucket
                entries.append(bucket)
            else:
                bucket["roots"].append(root.name)
                bucket["fragments"].append(fragment)
                bucket["times"].extend(times)
        else:
            entries.append(
                {
                    "kind": "single",
                    "root": root.name,
                    "host": host,
                    "assignment": assignment,
                    "digest": digest,
                    "times": list(times),
                }
            )

    parts = []
    for item in entries:
        times = item["times"]
        if item["kind"] == "fragments" and len(item["fragments"]) > 1:
            parts.append(
                f"host {item['host']} ({len(item['fragments'])} fragments)"
                + (f", assignment {item['assignment']}" if item["assignment"] else "")
                + (f", campaign inputs {item['digest']}" if item["digest"] else "")
                + (f", {day(min(times))} to {day(max(times))}" if times else "")
            )
        elif item["kind"] == "fragments":
            parts.append(
                f"{item['roots'][0]}: host {item['host']}"
                + (f", assignment {item['assignment']}" if item["assignment"] else "")
                + f", fragment {item['fragments'][0]}"
                + (f", campaign inputs {item['digest']}" if item["digest"] else "")
                + (f", {day(min(times))} to {day(max(times))}" if times else "")
            )
        else:
            parts.append(
                f"{item['root']}: host {item['host']}"
                + (f", assignment {item['assignment']}" if item["assignment"] else "")
                + (f", campaign inputs {item['digest']}" if item["digest"] else "")
                + (f", {day(min(times))} to {day(max(times))}" if times else "")
            )
    return " · ".join(parts)


def collect(
    roots: Sequence[Path],
) -> tuple[dict[str, dict[str, Any]], collections.Counter, dict[str, int]]:
    """Latest results of configured profiles. Exclusions and absent Task configurations remain
    in run metadata for coverage audit, outside result statistics; real results still count."""
    rows = {}
    for root in roots:
        plan = json.loads((root / PLAN).read_text()) if (root / PLAN).is_file() else {}
        for name in plan.get("selected", []):
            rows.setdefault(
                name,
                {
                    "task": None,
                    "category": "not-run",
                    "accuracy": [],
                    "perf": [],
                    "backend": "",
                    "notes": "planned, no result",
                    "root": root.name,
                },
            )
        for item in plan.get("config_errors", []):
            rows[item["profile"]] = {
                "task": None,
                "category": "config-error",
                "accuracy": [],
                "perf": [],
                "backend": "",
                "notes": item.get("reason", ""),
                "root": root.name,
            }
    for root in roots:
        for directory in sorted(
            path for path in root.iterdir() if path.is_dir() and not KEPT_ASIDE.search(path.name)
        ):
            row = _row(directory)
            if row and row["time"] >= rows.get(directory.name, {}).get("time", float("-inf")):
                rows[directory.name] = {
                    **row,
                    "root": root.name,
                }  # the latest run of a profile wins
    rows = {
        profile: row
        for profile, row in rows.items()
        if row["category"] != "excluded"
        and not (
            row["category"] == "config-error"
            and str(row.get("notes", "")).startswith("no Task defaults")
        )
    }
    counts = collections.Counter(row["category"] for row in rows.values())
    ordered = [*CATEGORIES, *sorted(set(counts) - set(CATEGORIES))]
    return rows, counts, {category: position for position, category in enumerate(ordered)}


REGRESSION_MARGIN_PERCENT = 5.0


def annotate_regressions(
    rows: Mapping[str, dict[str, Any]],
    baseline: Mapping[str, Mapping[str, Any]],
    margin_percent: float = REGRESSION_MARGIN_PERCENT,
) -> None:
    """Compare TRTMC p50 per profile and timed request with a baseline run (for example the previous
    release); slower by more than the margin is noted as a regression (the category is unchanged). The native
    mode is not part of the key: it does not change the TRTMC time, and a baseline may have run another one."""

    def timed(perf: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        """TRTMC p50 per timed request (a mode the native side could not run has no TRTMC timing)."""
        found: dict[str, float] = {}
        for item in perf:
            p50 = (item.get("candidate") or {}).get("p50_ms")
            if p50:
                found.setdefault(str(item.get("request") or item.get("reference_mode")), p50)
        return found

    for profile, row in rows.items():
        previous = timed((baseline.get(profile) or {}).get("perf", []))
        for name, now in timed(row.get("perf", [])).items():
            before = previous.get(name)
            if before:
                change = (now / before - 1) * 100
                row.setdefault("baseline", {})[name] = change
                if change > margin_percent:
                    row["notes"] = (
                        f"regression: TRTMC {name} p50 +{change:.1f}% vs baseline; "
                        + row.get("notes", "")
                    ).strip("; ")


def summary(
    roots: Sequence[Path], baseline: Sequence[Path] = ()
) -> tuple[str, collections.Counter]:
    """Markdown summary of ``collect`` (optionally compared with baseline roots)."""
    rows, counts, rank = collect(roots)
    if baseline:
        annotate_regressions(rows, collect(baseline)[0])
    results = collections.Counter(signal(row) for row in rows.values())
    by_task: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for row in rows.values():
        by_task[row["task"] or "-"][signal(row)] += 1
    names = [SIGNAL_NAMES[result] for result in SIGNALS]
    lines = [
        "# TRTMC vs native qualification",
        "",
        f"{len(rows)} models from {', '.join(r.name for r in roots)}: "
        f"{sum(is_pass(row) for row in rows.values())} pass (Green + conclusive Yellow).",
        "",
        "Green: pass. Yellow: Perf about equal to native (counts as a pass); an inconclusive Acc of an older "
        "report does not count as a pass. Red: Acc or Perf worse than native beyond its margin. White: no valid comparison (an error or a "
        "failed build, or the comparison does not apply).",
        "",
        f"Native mode (torch.compile by default; eager where pinned or where compile failed): "
        f"{native_mode_counts(rows)}.",
        "",
        "| result | models |",
        "|---|---|",
        *(f"| {SIGNAL_NAMES[r]} | {results[r]} |" for r in SIGNALS),
        "",
        "## By Task",
        "",
        "| Task | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
        *(
            f"| {task} | " + " | ".join(str(by_task[task].get(r) or "") for r in SIGNALS) + " |"
            for task in sorted(by_task)
        ),
        "",
        "## Per model",
        "",
        "| result | model | Task | native mode | host | Acc (TRTMC · native) | "
        "Perf p50 (TRTMC · native) | reason |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for profile in sorted(
        rows, key=lambda p: (SIGNALS.index(signal(rows[p])), rows[p]["task"] or "", p)
    ):
        row = rows[profile]
        reason = signal_reason(profile, row).replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {SIGNAL_NAMES[signal(row)]} | {profile} | {row['task'] or '-'} | {native_mode(row)} | "
            f"{row['root']} | "
            f"{_accuracy_text(row['accuracy'])} | {_perf_text(profile, reported_perf(row))} | {reason} |"
        )
    native = {
        profile: row["aiperf_metrics"] for profile, row in rows.items() if row.get("aiperf_metrics")
    }
    if native:
        from . import aiperf_metrics

        lines += [
            "",
            "## AIPerf native client metrics (informational; no gate)",
            "",
            aiperf_metrics.NOTE,
        ]
        for profile, items in sorted(native.items()):
            lines += [
                "",
                f"### {profile}",
                "",
                *aiperf_metrics.markdown(
                    items, profile, (rows[profile].get("precision") or {}).get("native"), level=4
                ),
            ]
    return "\n".join(lines) + "\n", counts


REMOTE_ROOT = re.compile(r"^(?:(?P<name>[\w.-]+)=)?(?P<host>[\w.@-]+):(?P<path>/.*)$")
RESULT_FILES = (
    "report.json",
    "model.json",
    "build.json",
    "retention.json",
    "execution.jsonl",
    "execution.timing-recovered.jsonl",
    "execution.aligned.jsonl",
    "execution.rechecked.jsonl",
    "error.json",
    EXCLUSIONS,
    PLAN,
)
EVIDENCE_FILES = (
    "report.md",
    "phase-errors.log",
    "build.log",
    "error.log",
    "server.log",
    "result.json",
)
MAX_EVIDENCE_BYTES = "5M"


def fetch_roots(
    specs: Sequence[str], ssh: str, into: Path, *, evidence: bool = False
) -> list[Path]:
    """Result roots for ``summary``: local paths as given; ``[NAME=][USER@]HOST:/PATH`` fetched over ssh
    into ``into/NAME`` (default the host): result files, plus logs with ``evidence``."""
    import io
    import shlex
    import subprocess
    import tarfile

    from .config import ConfigError

    roots = []
    for spec in specs:
        match = REMOTE_ROOT.match(spec)
        if not match or Path(spec).exists():
            roots.append(Path(spec))
            continue
        target = into / (match["name"] or match["host"].rsplit("@", 1)[-1])
        target.mkdir(parents=True, exist_ok=True)
        names = " -o ".join(f"-name {shlex.quote(name)}" for name in RESULT_FILES)
        if evidence:  # result files up to <profile>/, logs below it
            logs = " -o ".join(f"-name {shlex.quote(name)}" for name in EVIDENCE_FILES)
            selection = (
                f"-maxdepth 7 -type f \\( \\( ! -path './*/*/*' \\( {names} \\) \\) -o "
                f"\\( -size -{MAX_EVIDENCE_BYTES} \\( {logs} \\) \\) \\)"
            )
        else:
            selection = f"-maxdepth 2 -type f \\( {names} \\)"
        command = (
            f"cd {shlex.quote(match['path'])} && find . {selection} -print0 | tar --null -T - -cf -"
        )
        fetched = subprocess.run(
            [*shlex.split(ssh), match["host"], command], capture_output=True, timeout=1800
        )
        if fetched.returncode:
            raise ConfigError(
                f"cannot fetch {spec}: {fetched.stderr.decode(errors='replace').strip()[-300:]}"
            )
        with tarfile.open(fileobj=io.BytesIO(fetched.stdout)) as archive:
            archive.extractall(target, filter="data")  # no paths outside the target
        roots.append(target)
    return roots


def parse_shard(value: str) -> tuple[int, int]:
    index, _, count = value.partition("/")
    if not (index.isdigit() and count.isdigit() and 0 <= int(index) < int(count)):
        print(
            f"trtmc-aiperf-qual: --shard must be INDEX/COUNT with 0 <= INDEX < COUNT, got {value!r}",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return int(index), int(count)
