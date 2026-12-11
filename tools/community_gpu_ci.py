#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the family-owned Community GPU smoke contract on an isolated instance."""

from __future__ import annotations

import json
import importlib.util
import os
import re
import sys
import shutil
import subprocess
import tempfile
import urllib.request
from urllib.parse import unquote, urlsplit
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
            if selected_cases and (
                "companion_hf_id" in manifest or "companion_hf_revision" in manifest
            ):
                companion_id = manifest.get("companion_hf_id")
                companion_revision = manifest.get("companion_hf_revision")
                if not isinstance(companion_id, str) or not companion_id:
                    raise ValueError("companion_hf_id must be a non-empty string")
                if not isinstance(companion_revision, str) or not re.fullmatch(
                    r"[0-9a-f]{40}", companion_revision
                ):
                    raise ValueError("companion_hf_revision must name an immutable revision")
                checkpoints.add((companion_id, companion_revision))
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
    )


def _stage_checkpoints(plans: tuple[FamilyPlan, ...], cache_dir: Path) -> None:
    """Resolve and cache each selected Hugging Face revision before offline E2E."""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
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
        if not any(
            (snapshot / name).is_file()
            for name in ("config.json", "model_index.json", "modular_model_index.json")
        ):
            raise CiError(
                f"staged checkpoint has no config.json or model_index.json or modular_model_index.json: {repo_id}@{resolved}"
            )
        print(f"Staged checkpoint {repo_id}@{resolved}")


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


def _stage_reference_source(repository: Path, plan: FamilyPlan, parent: Path) -> dict[str, str]:
    declaration = repository / "families" / plan.family / "tests/reference-source.json"
    if not declaration.is_file():
        return {}
    source = json.loads(declaration.read_text(encoding="utf-8"))
    if (
        not isinstance(source, dict)
        or set(source) != {"repository", "revision"}
        or not isinstance(source["repository"], str)
        or not isinstance(source["revision"], str)
        or not re.fullmatch(r"[0-9a-f]{40}", source["revision"])
    ):
        raise CiError(f"invalid reference source declaration for {plan.family}")
    name = unquote(source["repository"])
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", name) or any(
        part in {".", ".."} for part in name.split("/")
    ):
        raise CiError(f"invalid reference source repository for {plan.family}")
    parent.mkdir(parents=True, exist_ok=True)
    checkout = Path(tempfile.mkdtemp(prefix=f"{plan.family}-", dir=parent))
    git = ["git", "-C", str(checkout)]
    try:
        subprocess.run([*git, "init", "--quiet"], check=True, timeout=60)
        subprocess.run(
            [
                *git,
                "fetch",
                "--quiet",
                "--no-tags",
                "--depth=1",
                f"https://github.com/{name}.git",
                source["revision"],
            ],
            check=True,
            timeout=120,
        )
        subprocess.run(
            [*git, "checkout", "--quiet", "--detach", "FETCH_HEAD"], check=True, timeout=60
        )
        revision = subprocess.check_output(
            [*git, "rev-parse", "HEAD"], text=True, timeout=60
        ).strip()
        if revision != source["revision"]:
            raise CiError(f"reference source revision disagrees for {plan.family}")
    except subprocess.SubprocessError as error:
        raise CiError(f"could not stage the pinned reference source for {plan.family}") from error
    return {"TRTMC_REFERENCE_SOURCE_DIR": str(checkout)}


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


def _checkpoint_env(env: dict[str, str]) -> dict[str, str]:
    return {**env, "HF_HOME": env.get("HF_HOME", "/tmp/trtmc-community-huggingface")}


def _stage_and_reexec(repository: Path, env: dict[str, str]) -> None:
    """Replace the credentialed process before building or executing family code."""
    staged = []
    checkpoint_env = _checkpoint_env(env)
    for family in _selection_from_env(env):
        try:
            plan = family_plan(repository, family)
            _stage_checkpoints((plan,), Path(checkpoint_env["HF_HOME"]) / "hub")
            staged.append(family)
        except (CiError, OSError, ValueError, RuntimeError) as error:
            print(f"Community GPU checkpoint staging failed for {family}: {type(error).__name__}",
                  file=sys.stderr)
    runtime_env = {
        key: value
        for key, value in checkpoint_env.items()
        if key not in (*_HUB_TOKEN_ENV, "HF_TOKEN_PATH")
    }
    runtime_env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    runtime_env[_STAGED_FAMILIES_ENV] = json.dumps(staged)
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

    checkpoint_env = _checkpoint_env(env)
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
            if staged is None:
                _stage_checkpoints((plan,), Path(checkpoint_env["HF_HOME"]) / "hub")
            external_env = _stage_external_files(plan, build.parent / "trtmc-community-external")
            reference_env = _stage_reference_source(
                repository, plan, build.parent / "trtmc-community-reference"
            )
            runtime_env = {
                **checkpoint_env,
                **external_env,
                **reference_env,
                "CMAKE_CUDA_ARCHITECTURES": build_env["CMAKE_CUDA_ARCHITECTURES"],
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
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
        if any(env.get(key) for key in _HUB_TOKEN_ENV):
            _stage_and_reexec(Path.cwd(), env)
        else:
            run(Path.cwd(), env)
    except (CiError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
