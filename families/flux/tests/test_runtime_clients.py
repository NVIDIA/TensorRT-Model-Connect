# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from types import SimpleNamespace

from families.flux.tests.test_e2e import _runtime


def _environment(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    stage.mkdir()
    for name in ("trtmc", "test_flux_sdk_c", "test_flux_sdk_cpp"):
        path = stage / name
        path.write_text("#!/bin/sh\nexit 7\n")
        path.chmod(0o755)
    for name in ("libtrtmc_model_flux.so", "libtrtmc_backend_trt.so"):
        (stage / name).touch()
    build = tmp_path / "build"
    monkeypatch.setenv("TRTMC_RUNTIME_ROOT", str(stage))
    monkeypatch.setenv("TRTMC_NATIVE_BUILD_DIR", str(build))
    monkeypatch.delenv("TRTMC_BINARY", raising=False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)))
    return stage, build


def test_writable_tree_updates_both_consumers_and_keeps_explicit_cli(tmp_path, monkeypatch):
    stage, build = _environment(tmp_path, monkeypatch)
    src = tmp_path / "client.c"
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\nproject(flux_clients C)\n"
        "foreach(name test_flux_sdk_c test_flux_sdk_cpp)\n"
        "  add_executable(${name} client.c)\nendforeach()\n"
    )
    src.write_text("int main(void) { return 7; }\n")
    subprocess.run(["cmake", "-S", str(tmp_path), "-B", str(build)], check=True)
    subprocess.run(["cmake", "--build", str(build)], check=True)
    for name in ("test_flux_sdk_c", "test_flux_sdk_cpp"):
        assert subprocess.run([str(build / name)]).returncode == 7
    src.write_text("int main(void) { return 0; }\n")
    monkeypatch.setenv("TRTMC_BINARY", str(stage / "trtmc"))
    binary, _, clients = _runtime({})
    assert binary == stage / "trtmc"
    assert clients == {lang: build / f"test_flux_sdk_{lang}" for lang in ("c", "cpp")}
    for path in clients.values():
        subprocess.run([str(path)], check=True)


def test_prebuilt_runtime_uses_staged_consumers_without_cmake(tmp_path, monkeypatch):
    stage, build = _environment(tmp_path, monkeypatch)
    build.mkdir()
    (build / "CMakeCache.txt").touch()
    access = os.access

    def readonly(path, mode):
        return False if path == build and mode == os.W_OK else access(path, mode)

    def unexpected(*args, **kwargs):
        raise AssertionError("prebuilt execution attempted a build")

    monkeypatch.setattr(os, "access", readonly)
    monkeypatch.setattr(subprocess, "run", unexpected)
    binary, _, clients = _runtime({})
    assert binary == stage / "trtmc"
    assert clients == {lang: stage / f"test_flux_sdk_{lang}" for lang in ("c", "cpp")}
