# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from . import test_e2e


def test_split_staging_and_fresh_build(tmp_path, monkeypatch):
    runtime, build = tmp_path / "runtime", tmp_path / "build"
    runtime.mkdir()
    build.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRTMC_RUNTIME_ROOT", "runtime")
    monkeypatch.setenv("TRTMC_NATIVE_BUILD_DIR", "build")
    monkeypatch.delenv("TRTMC_BINARY", raising=False)

    def executable(path):
        path.touch()
        path.chmod(0o755)

    helpers = ("granite4_vision_e2e", "granite4_vision_preprocess", "granite4_vision_tokenizer")
    for name in helpers:
        executable(build / name)
    executable(build / "trtmc")
    assert test_e2e._native_paths() == (runtime, build / "trtmc", build)
    executable(runtime / "trtmc")
    assert test_e2e._native_paths() == (runtime, runtime / "trtmc", build)
    executable(tmp_path / "other-cli")
    monkeypatch.setenv("TRTMC_BINARY", "./other-cli")
    assert test_e2e._native_paths() == (runtime, tmp_path / "other-cli", build)
    monkeypatch.setenv("TRTMC_BINARY", "missing")
    with pytest.raises(AssertionError, match="missing native CLI"):
        test_e2e._native_paths()

    fresh = tmp_path / "fresh"
    fresh.mkdir()
    (fresh / "CMakeCache.txt").touch()
    monkeypatch.delenv("TRTMC_BINARY")
    monkeypatch.setenv("TRTMC_NATIVE_BUILD_DIR", str(fresh))
    monkeypatch.setenv("TRTMC_RUNTIME_ROOT", str(build / "libs"))
    (build / "libs").mkdir()

    def compile_targets(argv, *, check, timeout):
        assert argv == ["cmake", "--build", str(fresh), "--target", helpers[0], "trtmc"]
        for name in (*helpers, "trtmc"):
            executable(fresh / name)

    monkeypatch.setattr(test_e2e.subprocess, "run", compile_targets)
    assert test_e2e._native_paths() == (build / "libs", fresh / "trtmc", fresh)
