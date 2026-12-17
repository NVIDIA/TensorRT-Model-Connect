# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.informer.tests.test_e2e import MANIFEST, _native_paths, fixtures


def test_forecast_inputs_match_the_manifest_and_shifted_window():
    first, masked, shifted, repeated = fixtures()
    assert MANIFEST["testcases"][0]["inputs"] == first == repeated
    assert sum(masked["observed_mask"]) == 52
    assert shifted["future_time_features"][:-3] == first["future_time_features"][3:]
    assert shifted["static_categorical_features"] == [365]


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
