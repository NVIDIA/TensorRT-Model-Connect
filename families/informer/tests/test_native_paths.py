# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.informer.tests.test_e2e import _native_paths


def test_separate_prebuilt_helpers_and_cli(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    helpers = tmp_path / "helpers"
    helpers.mkdir()
    cli = runtime / "trtmc"
    helper = helpers / "informer_e2e"
    override = tmp_path / "other-cli"
    for executable in (cli, helper, override):
        executable.touch()
        executable.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRTMC_RUNTIME_ROOT", "runtime")
    monkeypatch.setenv("TRTMC_NATIVE_BUILD_DIR", "helpers")
    monkeypatch.delenv("TRTMC_BINARY", raising=False)
    assert _native_paths() == (runtime, cli, helper)
    monkeypatch.setenv("TRTMC_BINARY", "./other-cli")
    assert _native_paths() == (runtime, override, helper)
    monkeypatch.setenv("TRTMC_BINARY", "./missing-cli")
    with pytest.raises(AssertionError, match="missing native executable: .*missing-cli"):
        _native_paths()
