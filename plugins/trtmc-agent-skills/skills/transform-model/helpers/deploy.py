# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build and stage a native Linux runtime for one local, single-GPU TensorRT bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path.cwd()
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(ROOT / "core/builder"), str(ROOT)]

from tensorrt_model_connect.build import detect_local_platform  # noqa: E402
from tensorrt_model_connect.family_cli import load_family_cli  # noqa: E402


def _build(native: Path, sm: int, family: str, targets: list[str]) -> None:
    # Keep stdout reserved for the JSON receipt.
    subprocess.run(
        [
            "cmake",
            "-S",
            ROOT,
            "-B",
            native,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_CUDA_ARCHITECTURES={sm}-real",
            "-DTRTMC_BUILD_TESTS=OFF",
            "-DTRTMC_BUILD_EXAMPLES=OFF",
            "-DTRTMC_BUILD_SERVER=OFF",
            "-DTRTMC_ENABLE_BYOK=OFF",
            f"-DTRTMC_BUILD_FAMILIES={family}",
        ],
        stdout=sys.stderr,
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", native, "--parallel", "8", "--target", *targets],
        stdout=sys.stderr,
        check=True,
    )


def _inspect(directory: Path, bundle: Path) -> dict:
    result = subprocess.run(
        [directory / "trtmc", "inspect", bundle],
        cwd=directory,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def _targets(info: dict) -> list[str]:
    for field in ("family", "task"):
        if not re.fullmatch("[a-z][a-z0-9_]*", info[field]):
            raise ValueError(f"Invalid bundle {field}")
    if info["backend"] != "trt":
        raise ValueError("Only the trt backend is supported")
    if not any(
        s["length"] for name, s in info["sections"].items() if not name.startswith("trtmc.")
    ):
        raise ValueError("Bundle contains no family data")
    provenance = info.get("provenance") or {}
    if not isinstance(provenance, dict) or not isinstance(provenance.get("build") or {}, dict):
        raise ValueError("Invalid bundle build provenance")
    build = provenance.get("build") or {}
    if any(
        build.get(key) not in (None, 1) for key in ("tensor_parallel_size", "context_parallel_size")
    ):
        raise ValueError("A distributed bundle needs a family-specific deployment")
    family = info["family"]
    targets = ["trtmc_backend_trt", f"trtmc_model_{family}"]
    declaration = load_family_cli(family)
    if declaration and any(cmd["executor"] == "native" for cmd in declaration["commands"]):
        targets.append(f"trtmc_cli_{family}")
    return targets


def deploy(bundle: Path, out: Path, sm: int | None = None) -> dict:
    bundle = bundle.expanduser().absolute()
    out = out.expanduser().resolve()
    native, deploy_dir = out / "native", out / "deploy"
    if not bundle.is_file():
        raise ValueError("Supply one existing local bundle file")
    for path in (native, deploy_dir):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to replace {path}")
    if sm is None:
        sm = detect_local_platform()["sm"]
    if not 10 <= sm <= 999:
        raise ValueError("Expected a numeric CUDA architecture, for example --sm 103")

    native.mkdir(parents=True, mode=0o700)
    _build(native, sm, "", ["trtmc"])
    info = _inspect(native, bundle)
    family = info["family"]
    targets = _targets(info)
    _build(native, sm, family, targets)
    files = ["trtmc", "libtrtmc_core.so", "libtrtmc_runtime.so", "libtrtmc_c.so.1"]
    files.extend(f"lib{target}.so" for target in targets)
    if f"trtmc_cli_{family}" in targets:
        files.append(f"families/{family}/cli.json")
    extra = {p.name for p in native.glob("lib*.so*")} - set(files) - {"libtrtmc_c.so"}
    if extra:
        raise ValueError(f"Additional native libraries need manual deployment: {sorted(extra)}")
    if bundle.name in files or bundle.name == "families":
        raise ValueError("Bundle filename collides with the native runtime")

    with TemporaryDirectory(dir=out) as temporary:
        stage = Path(temporary)
        for name in files:
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(native / name, stage / name)
        shutil.copyfile(bundle, stage / bundle.name)
        if _inspect(stage, stage / bundle.name) != info:
            raise ValueError("Staged bundle metadata differs from the input")
        if deploy_dir.exists() or deploy_dir.is_symlink():
            raise FileExistsError(f"Refusing to replace {deploy_dir}")
        stage.rename(deploy_dir)
    return {
        "status": "staged",
        "inference": "not_run",
        "sm": sm,
        "family": family,
        "task": info["task"],
        "backend": info["backend"],
        "deploy_dir": str(deploy_dir),
        "bundle": str(deploy_dir / bundle.name),
        "files": [*files, bundle.name],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument(
        "--out", type=Path, required=True, help="Run directory without native/ or deploy/"
    )
    parser.add_argument("--sm", type=int, help="Target SM, defaulting to the current CUDA device")
    args = parser.parse_args()
    try:
        print(json.dumps(deploy(args.bundle, args.out, args.sm), sort_keys=True))
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
