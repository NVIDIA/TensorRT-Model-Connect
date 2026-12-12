# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve the manifest-pinned checkpoint and family-owned native helpers."""

import json
import os
import subprocess
from pathlib import Path

MANIFEST = json.loads((Path(__file__).parent / "manifests/flint-bf16.json").read_text())


def checkpoint_dir():
    explicit = os.environ.get("TRTMC_FLINT_CHECKPOINT")
    if explicit is not None:
        if not explicit:
            raise ValueError("TRTMC_FLINT_CHECKPOINT must name a checkpoint directory")
        root = Path(explicit)
    else:
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        ))
    if not (root / "config.json").is_file():
        raise FileNotFoundError(f"Flint checkpoint has no config.json: {root}")
    return root


def native_binary(name):
    root = os.environ.get("TRTMC_NATIVE_BUILD_DIR") or os.environ.get("TRTMC_RUNTIME_ROOT")
    if not root:
        raise RuntimeError("set TRTMC_NATIVE_BUILD_DIR to the Flint CTest build directory")
    binary = Path(root).resolve() / name
    if not binary.is_file():
        raise FileNotFoundError(f"build the {name} target: {binary}")
    return binary


def checkpoint_tools():
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime).resolve()
    override = os.environ.get("TRTMC_BINARY")
    helpers = ("flint_logits_trace", "test_flint_sdk_c", "test_flint_sdk_cpp")
    targets = list(helpers)
    local = (build / "CMakeCache.txt").is_file() and os.access(build, os.W_OK)

    def executable(name):
        if local:
            return build / name
        return next((p for p in (runtime / name, build / name) if p.is_file() and os.access(p, os.X_OK)), build / name)

    if override:
        binary = Path(override).resolve()
    elif runtime != build and (runtime / "trtmc").is_file():
        binary = runtime / "trtmc"
    else:
        binary = executable("trtmc")
        if local:
            targets.append("trtmc")
    if local:
        subprocess.run(["cmake", "--build", str(build), "--target", *targets], check=True)
    paths = (binary, *(executable(name) for name in helpers))
    for path in paths:
        if not path.is_file() or not os.access(path, os.X_OK):
            raise FileNotFoundError(f"missing Flint checkpoint executable: {path}")
    return (runtime, *paths)
