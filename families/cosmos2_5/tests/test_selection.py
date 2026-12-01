# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from .conftest import pytest_collection_modifyitems
from .test_e2e import _index_cases


@pytest.mark.parametrize(
    ("selector", "model_args"),
    [
        ("cosmos-transfer25-missing", ()),
        ("cosmos-transfer25-edge-robot,cosmos-transfer25-missing", ()),
        (
            "cosmos-transfer25-edge-robot,cosmos-transfer25-missing",
            ("--e2e-model", "cosmos2_5"),
        ),
    ],
)
def test_unknown_e2e_case_fails_collection(selector, model_args):
    result = _collect_e2e("--e2e-testcase", selector, *model_args)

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


def test_model_filter_for_another_family_leaves_cosmos_unselected():
    result = _collect_e2e("--e2e-model", "other-family", "--e2e-testcase", "other-case")

    assert result.returncode == pytest.ExitCode.OK, result.stdout + result.stderr
    assert "cosmos-transfer25-edge-robot" not in result.stdout


def test_other_family_parameter_id_matches_selection(tmp_path):
    options = {"--e2e-testcase": ["other-case"], "--e2e-model": [], "--e2e-models-file": None}
    config = SimpleNamespace(getoption=options.__getitem__)
    own_item = SimpleNamespace(
        path=Path(__file__).with_name("test_e2e.py"),
        originalname="test_e2e",
        callspec=SimpleNamespace(params={}, id="placeholder"),
    )
    other_item = SimpleNamespace(
        path=tmp_path / "test_other_e2e.py",
        originalname="test_other_e2e",
        callspec=SimpleNamespace(params={"manifest": {}, "case": {}}, id="other-case"),
    )

    with pytest.raises(pytest.UsageError, match="names no E2E case"):
        pytest_collection_modifyitems(config, [own_item])
    pytest_collection_modifyitems(config, [own_item, other_item])


@pytest.mark.parametrize(
    ("profile", "case", "message"),
    [
        ("profile-a", "case-b", "manifest name: profile-a"),
        ("profile-b", "case-a", "testcase name: case-a"),
    ],
)
def test_duplicate_e2e_names_are_rejected(profile, case, message):
    manifests = [
        {"name": "profile-a", "testcases": [{"name": "case-a"}]},
        {"name": profile, "testcases": [{"name": case}]},
    ]

    with pytest.raises(ValueError, match=message):
        _index_cases(manifests)
