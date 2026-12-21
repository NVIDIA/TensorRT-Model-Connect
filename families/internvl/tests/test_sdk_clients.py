# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import struct
from pathlib import Path
import sys
from types import SimpleNamespace

from families.internvl.tests import test_e2e


def test_public_client_staging_and_build_selection(tmp_path, monkeypatch):
    runtime, build = tmp_path / "stage", tmp_path / "build"
    runtime.mkdir()
    build.mkdir()
    for root in (runtime, build):
        for name in ("test_internvl_sdk_c", "test_internvl_sdk_cpp", "trtmc"):
            path = root / name
            path.symlink_to(Path(sys.executable).resolve())
    for name in ("libtrtmc_backend_trt.so", "libtrtmc_model_internvl.so"):
        (runtime / name).touch()
    (build / "CMakeCache.txt").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRTMC_RUNTIME_ROOT", "stage")
    monkeypatch.setenv("TRTMC_NATIVE_BUILD_DIR", "build")
    monkeypatch.setenv("TRTMC_BINARY", "./stage/trtmc")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)))
    commands = []
    monkeypatch.setattr(test_e2e.subprocess, "run", lambda command, **_: commands.append(command))
    binary, _, clients = test_e2e._runtime({"tensor_parallel_size": 1})
    assert binary == Path(sys.executable).resolve()
    assert commands == [["cmake", "--build", str(build), "--target", "test_internvl_sdk_c", "test_internvl_sdk_cpp"]]
    assert clients == {lang: build / f"test_internvl_sdk_{lang}" for lang in ("c", "cpp")}
    commands.clear()
    original = os.access
    monkeypatch.setattr(os, "access", lambda path, mode: False if path == build and mode == os.W_OK else original(path, mode))
    _, _, clients = test_e2e._runtime({"tensor_parallel_size": 1})
    assert not commands
    assert clients == {lang: runtime / f"test_internvl_sdk_{lang}" for lang in ("c", "cpp")}


def test_c_fixture_preserves_tokens_and_utf8_bytes(tmp_path):
    data = {"prompt": "下\u0000", "source_ids": [7, 2], "token_ids": [3], "text": "白", "max_new_tokens": 3}
    args = test_e2e._sdk_command("c", tmp_path/"c", tmp_path/"plan", tmp_path, data, tmp_path/"case.json")
    assert (tmp_path/"case.bin").read_bytes() == (
        struct.pack("=5I3i", 2, 1, 4, 3, 3, 7, 2, 3) + data["prompt"].encode() + data["text"].encode())
    assert args[-1] == str(tmp_path/"case.bin")
