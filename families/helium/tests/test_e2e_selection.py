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
            iter_markers=lambda _: iter(()),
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


def test_fail_when_the_matching_case_belongs_to_an_unselected_family():
    with pytest.raises(pytest.fail.Exception, match="not match"):
        _require_selected(CASE["name"], _request("helium,qwen", "vivit-b-16x2-fp32"))


@pytest.mark.parametrize("testcase", ["", CASE["name"]])
def test_fail_when_model_typo_excludes_the_only_collected_case(testcase):
    request = _request("helium-typo", testcase)
    request.session.items = request.session.items[:1]
    with pytest.raises(pytest.fail.Exception, match="not match"):
        try:
            _require_selected(CASE["name"], request)
        except pytest.skip.Exception as error:
            raise AssertionError("An unmatched selection must fail") from error


def test_skip_when_only_the_other_family_matches_both_filters():
    with pytest.raises(pytest.skip.Exception, match="was not selected"):
        _require_selected(CASE["name"], _request("vivit", "vivit-b-16x2-fp32"))
