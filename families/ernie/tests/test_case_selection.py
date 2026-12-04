# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ERNIE E2E testcase selection behavior."""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from families.ernie.tests.conftest import _known_testcases as conftest_known_testcases
from families.ernie.tests.test_e2e import _known_testcases, _resolve_selection


def test_unrelated_pytest_parameter_does_not_register_e2e_case():
    items = [
        SimpleNamespace(
            originalname="test_reference_e2e",
            callspec=SimpleNamespace(params={"case_name": "valid"}),
        ),
        SimpleNamespace(
            originalname="test_reference_e2e",
            callspec=SimpleNamespace(params={"case_name": None}),
        ),
        SimpleNamespace(
            originalname="test_unit",
            callspec=SimpleNamespace(params={"case_name": "unrelated"}),
        ),
        SimpleNamespace(originalname="test_unparametrized_e2e"),
    ]
    assert _known_testcases(items) == {"valid"}
    assert conftest_known_testcases(items) == {"valid"}


def test_explicit_family_with_unmatched_testcase_raises():
    with pytest.raises(pytest.UsageError, match="matched no cases"):
        _resolve_selection({"ernie"}, {"nonexistent-case"})


def test_other_family_selection_returns_empty():
    assert _resolve_selection({"bert"}, set()) == []


def test_unknown_testcase_fails_even_when_gpu_tests_deselected():
    repo_root = Path(__file__).resolve().parents[3]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-m",
            "not gpu and not trt",
            "families/ernie/tests/test_e2e.py",
            "--e2e-testcase",
            "nonexistent-ernie-case",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == int(pytest.ExitCode.USAGE_ERROR), proc.stdout + proc.stderr
    assert "Unknown E2E testcase(s)" in (proc.stdout + proc.stderr)
