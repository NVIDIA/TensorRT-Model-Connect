# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import sys

import pytest

from families.hyperclovax.tests import test_e2e as e2e


@pytest.mark.parametrize("writable", [True, False])
def test_preflight_refreshes_configured_helpers_and_accepts_staged_executables(tmp_path, monkeypatch, writable):
    build = tmp_path / "build"
    runtime = tmp_path / "runtime"
    build.mkdir()
    runtime.mkdir()
    (build / "CMakeCache.txt").touch()
    for name in ("libtrtmc_model_hyperclovax.so", "libtrtmc_backend_trt.so"):
        (runtime / name).touch()
    if not writable:
        (build / "trtmc").symlink_to(sys.executable)
    monkeypatch.chdir(build)
    monkeypatch.setenv("TRTMC_NATIVE_BUILD_DIR", ".")
    monkeypatch.setenv("TRTMC_BINARY", "./trtmc")
    monkeypatch.setenv("TRTMC_RUNTIME_ROOT", "../runtime")
    helpers = ("hyperclovax_tokenizer", "test_hyperclovax_sdk_c", "test_hyperclovax_sdk_cpp")
    for name in helpers:
        (runtime / name).symlink_to(sys.executable)
    calls = []
    real_access = os.access

    def access(path, mode):
        if mode == os.W_OK and Path(path) in (build, build / "CMakeCache.txt"):
            return writable
        return real_access(path, mode)

    def incremental(command, **_):
        assert writable, "staged helpers must not run CMake"
        assert command == ["cmake", "--build", str(build), "--target", *helpers, "trtmc"]
        calls.append(command)
        (build / "trtmc").symlink_to(sys.executable)
        for name in helpers:
            (build / name).symlink_to(sys.executable)

    monkeypatch.setattr(e2e.os, "access", access)
    monkeypatch.setattr(e2e.subprocess, "run", incremental)
    staged, binary, *actual = e2e._native_paths()
    assert staged == runtime and binary.is_absolute()
    assert binary.resolve() == (build / "trtmc").resolve()
    assert actual == [(build if writable else runtime) / name for name in helpers]
    assert len(calls) == int(writable)
