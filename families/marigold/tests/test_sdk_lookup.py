# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from . import test_e2e


@pytest.mark.parametrize("relative_build_dir", [False, True])
@pytest.mark.parametrize("already_built", [False, True])
def test_sdk_consumer_uses_native_build_tree(tmp_path, monkeypatch, already_built, relative_build_dir):
    native_build = tmp_path / "native"
    native_build.mkdir()
    runtime_root = tmp_path / "wheel" / "bin"
    runtime_root.mkdir(parents=True)
    binary = runtime_root / "trtmc"
    binary.touch()
    monkeypatch.chdir(native_build)
    monkeypatch.setenv("TRTMC_NATIVE_BUILD_DIR", "." if relative_build_dir else str(native_build))
    monkeypatch.setenv("TRTMC_RUNTIME_ROOT", str(runtime_root))
    monkeypatch.setenv("TRTMC_BINARY", str(binary))

    consumer = native_build / "test_marigold_sdk_cpp"
    calls = []

    def create_consumer():
        consumer.touch()
        consumer.chmod(0o755)

    def build_consumer(command, *, check, timeout):
        assert check and timeout > 0
        calls.append(command)
        create_consumer()

    if already_built:
        create_consumer()
    monkeypatch.setattr(test_e2e, "subprocess", SimpleNamespace(run=build_consumer))
    assert test_e2e._sdk_consumer() == consumer
    expected_build = ["cmake", "--build", str(native_build), "--target", consumer.name]
    assert calls == ([] if already_built else [expected_build])
    assert not (runtime_root / consumer.name).exists()
