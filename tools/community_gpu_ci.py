#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the family-owned Community GPU smoke contract on an isolated instance."""

from __future__ import annotations

import json
import importlib.util
import hashlib
import os
import re
import sys
import shutil
import struct
import tempfile
import urllib.request
from urllib.parse import urlsplit
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.ci.context import CiContext
from tools.ci.e2e import E2ERunner
from tools.ci.package import native_cli_library
from tools.ci.process import CiError


FAMILY_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
SHARED_SMOKE_FAMILIES = ("bert", "gpt2", "qwen", "timm_vit", "whisper")
_HUB_TOKEN_ENV = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
_STAGED_FAMILIES_ENV = "TRTMC_GPU_STAGED_FAMILIES"


@dataclass(frozen=True)
class FamilyPlan:
    """One family and the exact premerge cases/checkpoints selected for it."""

    family: str
    testcases: tuple[str, ...]
    checkpoints: tuple[tuple[str, str | None], ...]
    external_files: tuple[tuple[str, str], ...] = ()
    checkpoint_config_sources: tuple[tuple[str, str | None, str, str], ...] = ()


def _family_list(raw: str, label: str) -> tuple[str, ...]:
    """Parse one sorted, unique JSON family list from trusted job outputs."""
    try:
        values = json.loads(raw)
    except json.JSONDecodeError as error:
        raise CiError(f"{label} is not valid JSON: {error}") from error
    if not isinstance(values, list) or not all(
        isinstance(value, str) and FAMILY_PATTERN.fullmatch(value) for value in values
    ):
        raise CiError(f"{label} must be a JSON list of valid family names")
    if values != sorted(set(values)):
        raise CiError(f"{label} must be sorted and unique")
    return tuple(values)


def selected_families(
    scope: str,
    families: str,
    direct_families: str,
    added_families: str,
) -> tuple[str, ...]:
    """Resolve the family jobs without reading contributor-controlled shell text."""
    selected = _family_list(families, "TRTMC_GPU_FAMILIES")
    direct = _family_list(direct_families, "TRTMC_GPU_DIRECT_FAMILIES")
    added = _family_list(added_families, "TRTMC_GPU_ADDED_FAMILIES")
    if set(selected) & set(added):
        raise CiError("added families overlap the trusted family inventory")
    if not set(direct) <= set(selected):
        raise CiError("direct families must belong to the trusted family inventory")
    if scope == "all":
        return tuple(sorted(set(SHARED_SMOKE_FAMILIES) | set(direct) | set(added)))
    if scope == "families":
        if not selected or direct != selected or added:
            raise CiError("family scope requires existing families only")
        return selected
    raise CiError(f"GPU execution received non-GPU scope: {scope!r}")


def family_plan(repository: Path, family: str) -> FamilyPlan:
    """Read one family's manifests and select every explicitly premerge case."""
    if not FAMILY_PATTERN.fullmatch(family):
        raise CiError(f"invalid family name: {family!r}")
    root = repository / "families" / family
    required = (root / "model.py", root / "tests/test_e2e.py", root / "tests/manifests")
    missing = [str(path.relative_to(repository)) for path in required if not path.exists()]
    if missing:
        raise CiError(f"{family} GPU plan is missing: " + ", ".join(missing))

    cases: list[str] = []
    checkpoints: set[tuple[str, str | None]] = set()
    checkpoint_config_sources: dict[tuple[str, str | None], tuple[str, str]] = {}
    external_files: dict[str, str] = {}
    manifests = sorted((root / "tests/manifests").glob("*.json"))
    for path in manifests:
        try:
            manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            if manifest.get("family") != family:
                raise ValueError("family does not match its owner directory")
            manifest_cases = manifest["testcases"]
            if not isinstance(manifest_cases, list):
                raise ValueError("testcases must be a list")
            selected_cases = []
            for case in manifest_cases:
                if not isinstance(case, dict):
                    raise ValueError("every testcase must be an object")
                name = case.get("name")
                if not isinstance(name, str) or not name:
                    raise ValueError("every testcase requires a non-empty string name")
                if case.get("premerge") is True:
                    selected_cases.append(name)
            if selected_cases and "hf_id" in manifest:
                repo_id = manifest["hf_id"]
                revision = manifest.get("hf_revision")
                if not isinstance(repo_id, str) or not repo_id:
                    raise ValueError("hf_id must be a non-empty string")
                if revision is not None and (not isinstance(revision, str) or not revision):
                    raise ValueError("hf_revision must be a non-empty string when present")
                checkpoints.add((repo_id, revision))
                config_source = manifest.get("checkpoint_config")
                if config_source is not None:
                    if not isinstance(config_source, dict) or set(config_source) != {
                        "safetensors_file",
                        "metadata_key",
                    }:
                        raise ValueError(
                            "checkpoint_config requires safetensors_file and metadata_key"
                        )
                    source_file = config_source["safetensors_file"]
                    metadata_key = config_source["metadata_key"]
                    if not isinstance(source_file, str) or not all(
                        re.fullmatch(r"[A-Za-z0-9_.-]+", part) and part not in {".", ".."}
                        for part in source_file.split("/")
                    ):
                        raise ValueError("invalid checkpoint_config safetensors_file")
                    if not isinstance(metadata_key, str) or not metadata_key:
                        raise ValueError(
                            "checkpoint_config metadata_key must be a non-empty string"
                        )
                    config_key = (repo_id, revision)
                    source = (source_file, metadata_key)
                    if (
                        config_key in checkpoint_config_sources
                        and checkpoint_config_sources[config_key] != source
                    ):
                        raise ValueError("conflicting checkpoint_config sources")
                    checkpoint_config_sources[config_key] = source
            elif "checkpoint_config" in manifest:
                raise ValueError("checkpoint_config requires a selected Hugging Face checkpoint")
            if selected_cases:
                entries = manifest.get("external_files", [])
                if not isinstance(entries, list):
                    raise ValueError("external_files must be a list")
                for entry in entries:
                    if not isinstance(entry, dict) or set(entry) != {"path", "url"}:
                        raise ValueError("external file requires path and url")
                    relative, url = entry["path"], entry["url"]
                    if not isinstance(relative, str) or not all(
                        re.fullmatch(r"[A-Za-z0-9_.-]+", part) and part not in {".", ".."}
                        for part in relative.split("/")
                    ):
                        raise ValueError("invalid external file path")
                    if not isinstance(url, str):
                        raise ValueError("external file URL must be a string")
                    parsed = urlsplit(url)
                    if (
                        parsed.scheme != "https"
                        or not parsed.hostname
                        or parsed.username is not None
                        or parsed.password is not None
                        or parsed.fragment
                    ):
                        raise ValueError("external file URL requires unauthenticated HTTPS")
                    if relative in external_files and external_files[relative] != url:
                        raise ValueError("conflicting external file paths")
                    external_files[relative] = url
            cases.extend(selected_cases)
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise CiError(f"invalid GPU manifest {path}: {error}") from error

    if not manifests:
        raise CiError(f"{family} has no E2E manifests")
    if not cases:
        raise CiError(f"{family} has no E2E testcase marked premerge")
    duplicates = sorted(name for name, count in Counter(cases).items() if count > 1)
    if duplicates:
        raise CiError(f"{family} has duplicate premerge E2E cases: " + ", ".join(duplicates))
    return FamilyPlan(
        family=family,
        testcases=tuple(sorted(cases)),
        checkpoints=tuple(sorted(checkpoints, key=lambda item: (item[0], item[1] or ""))),
        external_files=tuple(sorted(external_files.items())),
        checkpoint_config_sources=tuple(
            (repo_id, revision, source_file, metadata_key)
            for (repo_id, revision), (source_file, metadata_key) in sorted(
                checkpoint_config_sources.items(), key=lambda item: (item[0][0], item[0][1] or "")
            )
        ),
    )


def _resolve_checkpoint_snapshots(
    plans: tuple[FamilyPlan, ...], cache_dir: Path
) -> tuple[dict[str, str | None], ...]:
    """Resolve and cache selected Hugging Face revisions without loading family code."""
    if not any(plan.checkpoints for plan in plans):
        return ()
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    resolved_checkpoints: dict[tuple[str, str | None], tuple[str, Path]] = {}
    declared_config_sources = {
        (repo_id, revision)
        for plan in plans
        for repo_id, revision, _source_file, _metadata_key in plan.checkpoint_config_sources
    }
    for repo_id, requested_revision in sorted(
        {checkpoint for plan in plans for checkpoint in plan.checkpoints},
        key=lambda item: (item[0], item[1] or ""),
    ):
        resolved = api.model_info(repo_id, revision=requested_revision).sha
        if not isinstance(resolved, str) or not re.fullmatch(r"[0-9a-f]{40}", resolved):
            raise CiError(f"Hugging Face did not resolve an immutable revision for {repo_id}")
        snapshot = Path(
            snapshot_download(
                repo_id=repo_id,
                revision=requested_revision,
                cache_dir=cache_dir,
            )
        )
        if snapshot.name != resolved:
            raise CiError(
                f"checkpoint revision changed while staging {repo_id}: "
                f"resolved={resolved}, downloaded={snapshot.name}"
            )
        has_manifest_config = any(
            (snapshot / name).is_file() for name in ("config.json", "model_index.json")
        )
        if not has_manifest_config and (repo_id, requested_revision) not in declared_config_sources:
            raise CiError(
                f"staged checkpoint has no config.json or model_index.json: {repo_id}@{resolved}"
            )
        print(f"Staged checkpoint {repo_id}@{resolved}")
        resolved_checkpoints[(repo_id, requested_revision)] = (resolved, snapshot)
    return tuple(
        {
            "family": plan.family,
            "repo_id": repo_id,
            "requested_revision": requested_revision,
            "resolved_revision": resolved,
            "path": str(snapshot),
        }
        for plan in plans
        for repo_id, requested_revision in plan.checkpoints
        for resolved, snapshot in (resolved_checkpoints[(repo_id, requested_revision)],)
    )


def _stage_checkpoints(
    plans: tuple[FamilyPlan, ...],
    staged: tuple[dict[str, str | None], ...],
    cache_dir: Path,
) -> tuple[dict[str, str | None], ...]:
    """Materialize declared checkpoint configs and require config.json unconditionally."""
    by_checkpoint = {
        (entry["family"], entry["repo_id"], entry["requested_revision"]): entry for entry in staged
    }
    prepared_records = []
    for plan in plans:
        for repo_id, requested_revision in plan.checkpoints:
            key = (plan.family, repo_id, requested_revision)
            try:
                entry = by_checkpoint[key]
                snapshot = Path(entry["path"])
                resolved = entry["resolved_revision"]
            except (KeyError, TypeError) as error:
                raise CiError(
                    f"staged checkpoint is missing for {plan.family}: {repo_id}"
                ) from error
            path = snapshot
            config_source = next(
                (
                    (source_file, metadata_key)
                    for source_repo, source_revision, source_file, metadata_key in plan.checkpoint_config_sources
                    if (source_repo, source_revision) == (repo_id, requested_revision)
                ),
                None,
            )
            if not (path / "config.json").is_file() and config_source is not None:
                identity = hashlib.sha256(
                    f"{plan.family}@{repo_id}@{resolved}".encode()
                ).hexdigest()
                path = _materialize_checkpoint_config(
                    snapshot,
                    *config_source,
                    cache_dir.parent / "trtmc-community-staged-checkpoints",
                    identity,
                )
            has_config = (path / "config.json").is_file()
            has_model_index = (path / "model_index.json").is_file()
            if config_source is not None and not has_config:
                raise CiError(f"staged checkpoint {repo_id}@{resolved} is missing config.json")
            if not has_config and not has_model_index:
                raise CiError(
                    f"staged checkpoint {repo_id}@{resolved} has no config.json or model_index.json"
                )
            prepared_records.append({**entry, "path": str(path)})
    return tuple(prepared_records)


def _materialize_checkpoint_config(
    snapshot: Path,
    safetensors_file: str,
    metadata_key: str,
    overlay_root: Path,
    identity: str,
) -> Path:
    source = snapshot / safetensors_file
    resolved_source = source.resolve()
    snapshot_root = snapshot.resolve()
    blob_root = snapshot_root.parent.parent / "blobs"
    try:
        resolved_source.relative_to(snapshot_root)
    except ValueError as error:
        try:
            if not source.is_symlink() or blob_root.is_symlink():
                raise ValueError
            resolved_source.relative_to(blob_root.resolve())
        except ValueError:
            raise CiError(
                "checkpoint config source is outside the pinned snapshot cache"
            ) from error
    try:
        with resolved_source.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise CiError("checkpoint safetensors header is truncated")
            header_size = struct.unpack("<Q", prefix)[0]
            if not 0 < header_size <= 16 * 1024 * 1024:
                raise CiError("checkpoint safetensors header size is invalid")
            header_bytes = stream.read(header_size)
        if len(header_bytes) != header_size:
            raise CiError("checkpoint safetensors header is truncated")
        header = json.loads(header_bytes)
        config_text = header["__metadata__"][metadata_key]
        config = json.loads(config_text)
        if not isinstance(config, dict):
            raise CiError("embedded checkpoint config must be a JSON object")
    except CiError:
        raise
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise CiError(f"checkpoint has no valid embedded {metadata_key} config") from error

    overlay_root.mkdir(parents=True, exist_ok=True)
    overlay = Path(tempfile.mkdtemp(prefix=f"{identity}-", dir=overlay_root))
    for item in snapshot.rglob("*"):
        if item.is_file():
            resolved_item = item.resolve()
            try:
                resolved_item.relative_to(snapshot_root)
            except ValueError as error:
                try:
                    if not item.is_symlink() or blob_root.is_symlink():
                        raise ValueError
                    resolved_item.relative_to(blob_root.resolve())
                except ValueError:
                    raise CiError("checkpoint file is outside the pinned snapshot cache") from error
            target = overlay / item.relative_to(snapshot)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(resolved_item)
    (overlay / "config.json").write_text(json.dumps(config, sort_keys=True), encoding="utf-8")
    return overlay


def _checkpoint_environment(
    family: str,
    environment: dict[str, str],
    staged_environment: dict[str, str],
) -> dict[str, str]:
    result = dict(environment)
    result.pop(f"TRTMC_{family.upper()}_MODEL_DIR", None)
    result.update(staged_environment)
    result.pop("HF_TOKEN", None)
    result.pop("HUGGING_FACE_HUB_TOKEN", None)
    result.pop("HF_TOKEN_PATH", None)
    return result


def _resolve_checkpoint_cache(environment: dict[str, str]) -> tuple[dict[str, str], Path]:
    checkpoint_env = {
        **environment,
        "HF_HOME": environment.get("HF_HOME", "/tmp/trtmc-community-huggingface"),
    }
    cache_dir = Path(
        checkpoint_env.get("HF_HUB_CACHE") or Path(checkpoint_env["HF_HOME"]) / "hub"
    ).resolve()
    checkpoint_env["HF_HUB_CACHE"] = str(cache_dir)
    return checkpoint_env, cache_dir


class _HttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject a downgrade before urllib follows any redirect hop."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise CiError("external file redirected away from HTTPS")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _stage_external_files(plan: FamilyPlan, parent: Path) -> dict[str, str]:
    """Stage declared public assets before offline tests, without Hub credentials.

    A fresh directory prevents reuse of stale files or contributor symlinks.
    Downloads are atomic and failures never publish a model directory.
    """
    if not plan.external_files:
        return {}
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f"{plan.family}-", dir=parent))
    opener = urllib.request.build_opener(_HttpsRedirectHandler())
    try:
        for relative, url in plan.external_files:
            output = root / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_name(output.name + ".part")
            request = urllib.request.Request(url, headers={"User-Agent": "TRTMC-CI"})
            with (
                opener.open(request, timeout=120) as source,
                temporary.open("wb") as target,
            ):
                if urlsplit(source.geturl()).scheme != "https":
                    raise CiError("external file redirected away from HTTPS")
                shutil.copyfileobj(source, target)
            if temporary.stat().st_size == 0:
                raise CiError(f"empty external file: {relative}")
            temporary.replace(output)
    except Exception:
        shutil.rmtree(root)
        raise
    return {f"TRTMC_{plan.family.upper()}_MODEL_DIR": str(root)}


def _install_family_requirements(context: CiContext, plans: tuple[FamilyPlan, ...]) -> None:
    """Install only dependency declarations owned by selected families."""
    for plan in plans:
        requirements = context.repository / "families" / plan.family / "requirements.txt"
        if requirements.is_file():
            context.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    "--requirement",
                    requirements,
                ],
                limit="10m",
            )


def _runtime_root(build: Path, plan: FamilyPlan, repository: Path | None = None) -> Path:
    """Create one family-local runtime tree expected by E2ERunner."""
    runtime = build.parent / f"trtmc-community-runtime-{plan.family}/tensorrt_model_connect/bin"
    runtime.mkdir(parents=True)
    names = (
        "libtrtmc_core.so",
        "libtrtmc_runtime.so",
        "libtrtmc_c.so",
        "libtrtmc_c.so.1",
        "libtrtmc_backend_trt.so",
        f"libtrtmc_model_{plan.family}.so",
    )
    for name in names:
        source = build / name
        if not source.is_file():
            raise CiError(f"native Community GPU build is missing {source}")
        (runtime / name).symlink_to(source.resolve())
    declaration = build / "families" / plan.family / "cli.json"
    if (
        repository is not None
        and (repository / "families" / plan.family / "cli.json").is_file()
        and not declaration.is_file()
    ):
        raise CiError(f"native Community GPU build has no CLI declaration for {plan.family}")
    if declaration.is_file():
        destination = runtime / "families" / plan.family / "cli.json"
        destination.parent.mkdir(parents=True)
        destination.symlink_to(declaration.resolve())
        if library := native_cli_library(declaration):
            if not (build / library).is_file():
                raise CiError(f"native Community GPU build is missing {library}")
            (runtime / library).symlink_to((build / library).resolve())

    site_packages = runtime.parent.parent
    for package_name in ("tensorrt_libs", "torch"):
        specification = importlib.util.find_spec(package_name)
        if specification is None or not specification.submodule_search_locations:
            continue
        source = Path(next(iter(specification.submodule_search_locations))).resolve()
        (site_packages / package_name).symlink_to(source, target_is_directory=True)
    return runtime


def _selection_from_env(env: dict[str, str]) -> tuple[str, ...]:
    return selected_families(
        env.get("TRTMC_GPU_SCOPE", ""),
        env.get("TRTMC_GPU_FAMILIES", ""),
        env.get("TRTMC_GPU_DIRECT_FAMILIES", ""),
        env.get("TRTMC_GPU_ADDED_FAMILIES", ""),
    )


def _stage_and_reexec(repository: Path, env: dict[str, str]) -> None:
    """Replace the credentialed process before building or executing family code."""
    staged = []
    staged_checkpoints: list[dict[str, str | None]] = []
    checkpoint_env, cache_dir = _resolve_checkpoint_cache(env)
    for family in _selection_from_env(env):
        try:
            plan = family_plan(repository, family)
            staged_checkpoints.extend(_resolve_checkpoint_snapshots((plan,), cache_dir) or ())
            staged.append(family)
        except (CiError, OSError, ValueError, RuntimeError) as error:
            print(
                f"Community GPU checkpoint staging failed for {family}: {type(error).__name__}",
                file=sys.stderr,
            )
    runtime_env = {
        key: value
        for key, value in checkpoint_env.items()
        if key not in (*_HUB_TOKEN_ENV, "HF_TOKEN_PATH")
    }
    runtime_env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    runtime_env[_STAGED_FAMILIES_ENV] = json.dumps(staged)
    runtime_env["TRTMC_GPU_STAGED_CHECKPOINTS"] = json.dumps(staged_checkpoints)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(sys.executable, [sys.executable, "-m", "tools.community_gpu_ci"], runtime_env)


def run(repository: Path, env: dict[str, str]) -> None:
    """Build native contracts, stage checkpoints, and execute selected E2E cases."""
    repository = repository.resolve()
    selected = _selection_from_env(env)
    staged = (
        _family_list(env[_STAGED_FAMILIES_ENV], _STAGED_FAMILIES_ENV)
        if _STAGED_FAMILIES_ENV in env
        else None
    )
    checkpoint_env, cache_dir = _resolve_checkpoint_cache(env)
    try:
        raw_staged = json.loads(env.get("TRTMC_GPU_STAGED_CHECKPOINTS", "[]"))
        if not isinstance(raw_staged, list):
            raise ValueError("staged checkpoints must be a list")
    except json.JSONDecodeError as error:
        raise CiError(f"TRTMC_GPU_STAGED_CHECKPOINTS is not valid JSON: {error}") from error
    failures: list[tuple[str, str]] = []
    plans: list[FamilyPlan] = []
    for family in selected:
        try:
            if staged is not None and family not in staged:
                raise CiError("checkpoint staging did not complete")
            plans.append(family_plan(repository, family))
        except (CiError, OSError, ValueError) as error:
            failures.append((family, str(error)))
            print(
                f"Community GPU family failed during planning: {family}: {error}", file=sys.stderr
            )
    if not plans:
        details = "; ".join(f"{family}: {error}" for family, error in failures)
        raise CiError(f"Community GPU family failures: {details}")

    eligible_plans = []
    staged_checkpoints = []
    for plan in plans:
        try:
            if staged is None:
                raw = _resolve_checkpoint_snapshots((plan,), cache_dir)
            elif plan.checkpoints:
                raw = tuple(entry for entry in raw_staged if entry.get("family") == plan.family)
                if not raw:
                    raise CiError("checkpoint staging did not complete")
            else:
                raw = ()
            if staged is None or plan.checkpoints:
                staged_checkpoints.extend(_stage_checkpoints((plan,), raw, cache_dir) or ())
            eligible_plans.append(plan)
        except (CiError, OSError, ValueError, RuntimeError) as error:
            failures.append((plan.family, str(error)))
            print(
                f"Community GPU checkpoint staging failed for {plan.family}: {error}",
                file=sys.stderr,
            )
    plans = eligible_plans
    if not plans:
        details = "; ".join(f"{family}: {error}" for family, error in failures)
        raise CiError(f"Community GPU family failures: {details}")

    build_env = {
        **env,
        "CMAKE_CUDA_ARCHITECTURES": env.get("CMAKE_CUDA_ARCHITECTURES", "89"),
    }
    context = CiContext(repository, build_env)
    context.run(
        [
            sys.executable,
            "-c",
            "import torch; assert torch.cuda.is_available(); "
            "print(f'GPU count: {torch.cuda.device_count()}')",
        ]
    )

    build = Path(env.get("TRTMC_NATIVE_BUILD_DIR", "/tmp/trtmc-community-gpu-build"))
    if not build.is_absolute() or Path("/tmp") not in build.parents:
        raise CiError(f"Community GPU build directory must be inside /tmp: {build}")
    if build.exists():
        raise CiError(f"Community GPU build directory already exists: {build}")
    context.run(
        [
            "cmake",
            "-S",
            repository,
            "-B",
            build,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DTRTMC_BUILD_TESTS=ON",
            "-DTRTMC_BUILD_EXAMPLES=OFF",
        ]
    )
    context.run(
        [
            "cmake",
            "--build",
            build,
            "--parallel",
            "8",
            "--target",
            "trtmc",
            "trtmc_backend_trt",
        ],
        limit=env.get("CPP_BUILD_TIMEOUT", "30m"),
    )

    for plan in plans:
        print(f"Running Community GPU E2E: {plan.family} ({', '.join(plan.testcases)})")
        try:
            _install_family_requirements(context, (plan,))
            targets = [f"trtmc_model_{plan.family}"]
            declaration = repository / "families" / plan.family / "cli.json"
            if declaration.is_file() and native_cli_library(declaration) is not None:
                targets.append(f"trtmc_cli_{plan.family}")
            context.run(
                [
                    "cmake",
                    "--build",
                    build,
                    "--parallel",
                    "8",
                    "--target",
                    *targets,
                ],
                limit=env.get("CPP_BUILD_TIMEOUT", "30m"),
            )
            runtime_root = _runtime_root(build, plan, repository)
            external_env = _stage_external_files(plan, build.parent / "trtmc-community-external")
            runtime_env = {
                **_checkpoint_environment(plan.family, checkpoint_env, external_env),
                "CMAKE_CUDA_ARCHITECTURES": build_env["CMAKE_CUDA_ARCHITECTURES"],
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "TRTMC_GPU_STAGED_CHECKPOINTS": json.dumps(
                    [entry for entry in staged_checkpoints if entry["family"] == plan.family]
                ),
                "PYTHONPATH": ":".join(
                    (
                        str(repository / "core/builder"),
                        str(repository / "apps/benchmark"),
                        str(repository),
                    )
                ),
                "TRTMC_BINARY": str(build / "trtmc"),
                "TRTMC_RUNTIME_ROOT": str(runtime_root),
                "TRTMC_NATIVE_BUILD_DIR": str(build),
                "TRTMC_E2E_TIMEOUT": env.get("TRTMC_E2E_TIMEOUT", "40m"),
            }
            E2ERunner(CiContext(repository, runtime_env))._run(
                (plan.family,),
                plan.testcases,
            )
            print(f"Community GPU family passed: {plan.family}")
        except (CiError, OSError, ValueError) as error:
            failures.append((plan.family, str(error)))
            print(f"Community GPU family failed: {plan.family}: {error}", file=sys.stderr)
    if failures:
        details = "; ".join(f"{family}: {error}" for family, error in failures)
        raise CiError(f"Community GPU family failures: {details}")


def main() -> int:
    """Run the environment-driven Community GPU entrypoint."""
    try:
        env = dict(os.environ)
        if any(env.get(key) for key in (*_HUB_TOKEN_ENV, "HF_TOKEN_PATH")):
            _stage_and_reexec(Path.cwd(), env)
        else:
            run(Path.cwd(), env)
    except (CiError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
