# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "selector",
    ["cosmos-transfer25-missing", "cosmos-transfer25-edge-robot,cosmos-transfer25-missing"],
)
def test_unknown_e2e_case_fails_collection(selector):
    result = _collect_e2e("--e2e-testcase", selector)

    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stdout + result.stderr
    assert "names no E2E case of this session: cosmos-transfer25-missing" in result.stderr


def _collect_e2e(*options):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            str(Path(__file__).with_name("test_e2e.py")),
            *options,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_known_e2e_case_collects():
    result = _collect_e2e("--e2e-testcase", "cosmos-transfer25-edge-robot")

    assert result.returncode == pytest.ExitCode.OK, result.stdout + result.stderr
    assert "test_e2e[cosmos-transfer25-edge-robot]" in result.stdout


def test_sibling_e2e_case_collects():
    sibling_e2e = Path(__file__).resolve().parents[2] / "clef/tests/test_e2e.py"
    result = _collect_e2e(str(sibling_e2e), "--e2e-testcase", "clef-flash-invoice")

    assert result.returncode == pytest.ExitCode.OK, result.stdout + result.stderr
    assert "test_e2e[clef-flash-invoice]" in result.stdout
