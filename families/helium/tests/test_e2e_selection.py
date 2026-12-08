# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest

from families.helium.tests.test_e2e import CASE, _require_selected


def _request(models, testcase):
    options = {"--e2e-model": [models], "--e2e-testcase": [testcase]}
    items = [
        SimpleNamespace(
            originalname="test_official_checkpoint_e2e",
            path=Path("families") / family / "tests/test_e2e.py",
            callspec=SimpleNamespace(params={"case_name": name}),
        )
        for family, name in (("helium", CASE["name"]), ("vivit", "vivit-b-16x2-fp32"))
    ]
    return SimpleNamespace(
        config=SimpleNamespace(getoption=options.get), session=SimpleNamespace(items=items)
    )


def test_skip_when_another_selected_family_matches():
    with pytest.raises(pytest.skip.Exception, match="was not selected"):
        _require_selected(CASE["name"], _request("helium,vivit", "vivit-b-16x2-fp32"))


def test_fail_when_the_matching_case_is_excluded_by_model_filter():
    with pytest.raises(pytest.fail.Exception, match="not match"):
        _require_selected(CASE["name"], _request("helium", "vivit-b-16x2-fp32"))


def test_skip_when_another_family_is_selected_by_manifest_name():
    with pytest.raises(pytest.skip.Exception, match="was not selected"):
        _require_selected(CASE["name"], _request("vivit-b-16x2", ""))


def test_skip_when_another_family_matches_testcase_only_filter():
    with pytest.raises(pytest.skip.Exception, match="was not selected"):
        _require_selected(CASE["name"], _request("", "vivit-b-16x2-fp32"))


def test_fail_when_testcase_only_filter_matches_nothing():
    with pytest.raises(pytest.fail.Exception, match="not match"):
        _require_selected(CASE["name"], _request("", "missing-case"))


def test_joint_selection_accepts_a_foreign_manifest_alias():
    with pytest.raises(pytest.skip.Exception, match="was not selected"):
        _require_selected(CASE["name"], _request("helium,vivit-b-16x2", "vivit-b-16x2-fp32"))
