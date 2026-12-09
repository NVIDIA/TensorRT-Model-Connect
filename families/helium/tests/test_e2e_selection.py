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
            iter_markers=lambda: iter(()),
            path=Path("families") / family / "tests/test_e2e.py",
            callspec=SimpleNamespace(params={"case_name": name}),
        )
        for family, name in (("helium", CASE["name"]), ("vivit", "vivit-b-16x2-fp32"))
    ]
    return SimpleNamespace(
        config=SimpleNamespace(getoption=options.get), session=SimpleNamespace(items=items)
    )


def _assert_unmatched(request):
    with pytest.raises(pytest.fail.Exception, match="not match"):
        try:
            _require_selected(CASE["name"], request)
        except pytest.skip.Exception as error:
            raise AssertionError("An unmatched selection must fail") from error


def test_skip_when_another_selected_family_matches():
    with pytest.raises(pytest.skip.Exception, match="was not selected"):
        _require_selected(CASE["name"], _request("helium,vivit", "vivit-b-16x2-fp32"))


def test_fail_when_the_matching_case_is_excluded_by_model_filter():
    _assert_unmatched(_request("helium", "vivit-b-16x2-fp32"))


def test_model_only_foreign_manifest_selection_is_delegated():
    with pytest.raises(pytest.skip.Exception, match="was not selected"):
        _require_selected(CASE["name"], _request("vivit-b-16x2", ""))


def test_skip_when_another_family_matches_testcase_only_filter():
    with pytest.raises(pytest.skip.Exception, match="was not selected"):
        _require_selected(CASE["name"], _request("", "vivit-b-16x2-fp32"))


def test_fail_when_testcase_only_filter_matches_nothing():
    _assert_unmatched(_request("", "missing-case"))


def test_fail_when_the_matching_case_belongs_to_an_unselected_family():
    _assert_unmatched(_request("helium,qwen", "vivit-b-16x2-fp32"))


@pytest.mark.parametrize("testcase", ["", CASE["name"]])
def test_fail_when_model_typo_excludes_the_only_collected_case(testcase):
    request = _request("helium-typo", testcase)
    request.session.items = request.session.items[:1]
    _assert_unmatched(request)


def test_skip_when_only_the_other_family_matches_both_filters():
    with pytest.raises(pytest.skip.Exception, match="was not selected"):
        _require_selected(CASE["name"], _request("vivit", "vivit-b-16x2-fp32"))


def test_fail_when_combined_filters_name_no_collected_family():
    _assert_unmatched(_request("vivit-typo", "vivit-b-16x2-fp32"))


@pytest.mark.parametrize(
    ("name", "args", "kwargs"),
    [("skip", (), {}), ("skipif", (True,), {}), ("xfail", (), {"run": False})],
)
def test_fail_when_selected_sibling_will_not_run(name, args, kwargs):
    request = _request("vivit", "vivit-b-16x2-fp32")
    mark = SimpleNamespace(name=name, args=args, kwargs=kwargs)
    request.session.items[1].iter_markers = lambda: iter([mark])
    _assert_unmatched(request)


@pytest.fixture
def hstu_request():
    request = _request("hstu", "")
    sibling = request.session.items[1]
    sibling.path = Path("families/hstu/tests/test_e2e.py")
    sibling.callspec = SimpleNamespace(id="hstu-base-fp16", params={"dlrm_case": "hstu-base-fp16"})
    return request


def test_model_only_selection_accepts_family_with_different_case_parameter(hstu_request):
    with pytest.raises(pytest.skip.Exception, match="was not selected"):
        _require_selected(CASE["name"], hstu_request)


def test_family_match_does_not_bypass_exact_case_filter(hstu_request):
    hstu_request.config.getoption = {
        "--e2e-model": ["hstu"],
        "--e2e-testcase": ["missing-case"],
    }.get
    _assert_unmatched(hstu_request)


def test_combined_selection_accepts_pytest_case_id(hstu_request):
    hstu_request.config.getoption = {
        "--e2e-model": ["hstu"],
        "--e2e-testcase": ["hstu-base-fp16"],
    }.get
    with pytest.raises(pytest.skip.Exception, match="was not selected"):
        _require_selected(CASE["name"], hstu_request)


def test_other_case_parameter_does_not_claim_an_unmatched_model_filter(hstu_request):
    hstu_request.config.getoption = {"--e2e-model": ["helium-typo"]}.get
    _assert_unmatched(hstu_request)
