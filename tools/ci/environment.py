# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CI environment forwarding and opt-in isolated reference preparation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
from typing import TypedDict

from .context import CiContext
from .process import CiError


COMMON_ENVIRONMENT = (
    "CI_BASE_REF",
    "GITHUB_RUN_ID",
    "GITHUB_RUN_ATTEMPT",
    "SOURCE_QUALITY_TIMEOUT",
    "PYTHON_UNIT_TIMEOUT",
    "CPP_BUILD_TIMEOUT",
    "CPP_UNIT_TIMEOUT",
)

TRUSTED_ENVIRONMENT = COMMON_ENVIRONMENT + (
    "MODEL",
    "TRTMC_BINARY",
    "TRTMC_RUNTIME_ROOT",
    "TRTMC_NATIVE_BUILD_DIR",
    "TRTMC_E2E_TIMEOUT",
    "TRTMC_E2E_STOP_AFTER",
    "TRTMC_CI_STATE_DIR",
    "TRT_ROOT",
    "CMAKE_CUDA_ARCHITECTURES",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_MODULES_CACHE",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
)

OPTIONAL_HUGGING_FACE_ENVIRONMENT = (
    "HF_HUB_DISABLE_XET",
    "HF_HUB_DOWNLOAD_TIMEOUT",
    "HF_HUB_ETAG_TIMEOUT",
)


def forwarded_environment(names: tuple[str, ...], env: dict[str, str]) -> tuple[str, ...]:
    model_directories = sorted(
        name
        for name, value in env.items()
        if name.startswith("TRTMC_") and name.endswith("_MODEL_DIR") and value
    )
    return tuple(dict.fromkeys((*names, *model_directories)))


def environment_directory(repository: Path, family: str, env: dict[str, str]) -> Path:
    if re.fullmatch(r"[a-z][a-z0-9_]*", family) is None:
        raise CiError(f"Invalid reference family: {family!r}")
    return repository / (env.get("TRTMC_CI_STATE_DIR") or ".ci") / "reference" / family


class _NativeReferenceBuild(TypedDict):
    packages: list[str]
    jobs_env: str


def _native_reference_build(tests: Path) -> _NativeReferenceBuild | None:
    path = tests / "reference-build.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        packages = data["packages"]
        jobs_env = data["jobs_env"]
        if (
            set(data) != {"packages", "jobs_env"}
            or not isinstance(packages, list)
            or not packages
            or any(
                not isinstance(package, str)
                or re.fullmatch(
                    r"[A-Za-z0-9][A-Za-z0-9_.-]*==[A-Za-z0-9][A-Za-z0-9_.+-]*", package
                ) is None
                for package in packages
            )
            or not isinstance(jobs_env, str)
            or re.fullmatch(r"[A-Z][A-Z0-9_]*_N_WORKERS", jobs_env) is None
        ):
            raise ValueError("expected pinned packages and a worker environment variable")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise CiError(f"Invalid native reference build declaration: {path}") from error
    return {"packages": packages, "jobs_env": jobs_env}


def _native_reference_provenance(
    python: Path, build: _NativeReferenceBuild
) -> dict[str, str | None]:
    packages = [requirement.split("==", 1)[0] for requirement in build["packages"]]
    probe = """
from hashlib import sha256
from importlib.metadata import distribution, PackageNotFoundError
import json
from pathlib import Path
import sys
import sysconfig

site = Path(sysconfig.get_path("purelib")).resolve()


def fingerprint(name, local=False):
    dist = distribution(name)
    if local:
        location = Path(dist.locate_file("")).resolve()
        if location != site:
            raise RuntimeError(f"{name} was inherited from {location}")
    record = dist.read_text("RECORD")
    if not record:
        raise RuntimeError(f"{name} has no wheel installation record")
    return sha256(record.encode("utf-8")).hexdigest()


result = {"python_abi": sysconfig.get_config_var("SOABI")}
try:
    result["torch_record"] = fingerprint("torch")
except PackageNotFoundError:
    result["torch_record"] = None
for name in sys.argv[1:]:
    result[name] = fingerprint(name, local=True)
print(json.dumps(result))
"""
    try:
        result = subprocess.run(
            [python, "-I", "-c", probe, *packages], check=True, capture_output=True, text=True
        )
        return json.loads(result.stdout)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise CiError(f"Cannot verify native reference packages in {python.parent.parent}") from error


def prepared_python(repository: Path, family: str, env: dict[str, str]) -> Path:
    directory = environment_directory(repository, family, env)
    python = directory / "bin/python"
    receipt = directory / "ready.json"
    requirements = repository / "families" / family / "tests/requirements.txt"
    try:
        ready = json.loads(receipt.read_text(encoding="utf-8"))
        current = requirements.read_text(encoding="utf-8")
    except (OSError, ValueError) as error:
        raise CiError(
            f"Reference environment is not prepared; run MODEL={family} "
            "python -m tools.ci pipeline setup before offline execution"
        ) from error
    native_build = _native_reference_build(requirements.parent)
    if (
        not isinstance(ready, dict)
        or ready.get("requirements") != current
        or ready.get("native_build") != native_build
        or not python.is_file()
        or not os.access(python, os.X_OK)
    ):
        raise CiError(f"Reference environment is incomplete or stale: {directory}")
    if native_build and ready.get("native_provenance") != _native_reference_provenance(
        python, native_build
    ):
        raise CiError(f"Native reference build is stale: {directory}")
    # Keep the venv interpreter path: resolving its symlink loses the environment.
    return python.absolute()


def _base_site_packages() -> list[str]:
    return sorted({sysconfig.get_path("purelib"), sysconfig.get_path("platlib")})


class ReferenceEnvironment:
    def __init__(self, context: CiContext):
        self.context = context

    def prepare_selected(self) -> None:
        family = self.context.env.get("MODEL", "")
        if not family:
            return
        directory = environment_directory(self.context.repository, family, self.context.env)
        tests = self.context.repository / "families" / family / "tests"
        declarations = [
            json.loads(path.read_text(encoding="utf-8")).get("reference_environment")
            for path in sorted((tests / "manifests").glob("*.json"))
        ]
        if any(value not in (None, "isolated") for value in declarations):
            raise CiError(f"Unsupported reference environment declaration for {family}")
        if "isolated" not in declarations:
            return
        requirements = tests / "requirements.txt"
        if not requirements.is_file():
            raise CiError(f"Reference requirements are missing: {requirements}")
        contents = requirements.read_text(encoding="utf-8")
        native_build = _native_reference_build(tests)
        receipt = directory / "ready.json"
        receipt.unlink(missing_ok=True)
        self.context.run([sys.executable, "-m", "venv", directory])
        python = directory / "bin/python"
        result = self.context.run(
            [python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            capture_output=True,
        )
        site = Path(result.stdout.strip())
        if not site.is_relative_to(directory.absolute()):
            raise CiError(f"Reference interpreter returned an invalid package directory: {site}")
        # A nested venv does not inherit its parent venv's site-packages.
        # Append them after its own packages to reuse the installed CUDA/Torch
        # stack while reference package overrides stay private to this venv.
        base_packages = site / "trtmc_base_packages.pth"
        inherited_paths = "\n".join(_base_site_packages()) + "\n"
        if native_build:
            # Build prerequisites, including packages that provide startup
            # hooks, must install locally even at the same version as the base.
            base_packages.unlink(missing_ok=True)
        else:
            base_packages.write_text(inherited_paths, encoding="utf-8")
        pip_environment = ("PYTHONPATH", "PYTHONHOME", "PIP_TARGET", "PIP_PREFIX", "PIP_USER")
        pip_install = [python, "-m", "pip", "install", "--disable-pip-version-check"]
        self.context.run(
            [
                *pip_install,
                "--requirement",
                requirements,
            ],
            unset=pip_environment,
        )
        native_provenance = None
        if native_build:
            base_packages.write_text(inherited_paths, encoding="utf-8")
            # These CPU extensions build against packages installed into the reference venv above.
            self.context.run(
                [
                    *pip_install,
                    "--no-build-isolation",
                    "--ignore-installed",
                    "--no-deps",
                    "--no-binary=:all:",
                    "--no-cache-dir",
                    *native_build["packages"],
                ],
                updates={
                    "CUDA_VISIBLE_DEVICES": "",
                    native_build["jobs_env"]: "4",
                    "PATH": os.pathsep.join((
                        str(python.absolute().parent),
                        self.context.env.get("PATH", os.defpath),
                    )),
                },
                unset=pip_environment,
            )
            native_provenance = _native_reference_provenance(python, native_build)
        receipt.write_text(
            json.dumps(
                {
                    "requirements": contents,
                    "native_build": native_build,
                    "native_provenance": native_provenance,
                }
            ) + "\n",
            encoding="utf-8",
        )
        print(
            f"Prepared isolated reference interpreter: {prepared_python(self.context.repository, family, self.context.env)}"
        )
