# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Declared CI testcase selectors must reach checkpoint validation."""

from types import SimpleNamespace

import pytest

from . import test_e2e as owning


class CheckpointRequested(Exception):
    pass


@pytest.fixture
def checkpoint_boundary(monkeypatch):
    monkeypatch.setenv("TRTMC_MINIMAX_M3_MODEL_DIR", "/not-needed-for-selection")

    def required(name):
        assert name == "TRTMC_MINIMAX_M3_MODEL_DIR"
        raise CheckpointRequested

    monkeypatch.setattr(owning, "required", required)


@pytest.mark.parametrize(
    "option,values",
    [
        ("--e2e-model", ["minimax_m3"]),
        ("--e2e-model", [owning.MANIFEST["name"]]),
        ("--e2e-testcase", [owning.MANIFEST["testcases"][0]["name"]]),
        ("--e2e-testcase", ["unrelated," + owning.MANIFEST["testcases"][0]["name"]]),
        ("--e2e-testcase", ["unrelated", owning.MANIFEST["testcases"][0]["name"]]),
    ],
)
def test_explicit_selection_reaches_checkpoint(checkpoint_boundary, tmp_path, option, values):
    config = SimpleNamespace(getoption=lambda name: values if name == option else None)
    with pytest.raises(CheckpointRequested):
        owning.test_full_checkpoint_native_continuation_e2e(
            config, tmp_path, owning.MANIFEST["testcases"][0]["name"]
        )


def test_testcase_selection_file_reaches_checkpoint(checkpoint_boundary, tmp_path):
    selection = tmp_path / "selection.txt"
    selection.write_text(owning.MANIFEST["testcases"][0]["name"] + "\n")
    config = SimpleNamespace(
        getoption=lambda name: str(selection) if name == "--e2e-models-file" else None
    )
    with pytest.raises(CheckpointRequested):
        owning.test_full_checkpoint_native_continuation_e2e(
            config, tmp_path, owning.MANIFEST["testcases"][0]["name"]
        )


@pytest.mark.parametrize(
    "options", [{}, {"--e2e-model": ["unrelated"]}, {"--e2e-testcase": ["unrelated"]}]
)
def test_unselected_case_skips_before_checkpoint(checkpoint_boundary, tmp_path, options):
    config = SimpleNamespace(getoption=options.get)
    with pytest.raises(pytest.skip.Exception):
        owning.test_full_checkpoint_native_continuation_e2e(
            config, tmp_path, owning.MANIFEST["testcases"][0]["name"]
        )
