# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.glm4_moe.tests.test_e2e import _CASES, _require_selected


def request_for(models, cases, extra_cases=(), non_e2e_cases=()):
    options = {"--e2e-model": models, "--e2e-testcase": cases, "--e2e-models-file": None}
    collected = [
        SimpleNamespace(
            originalname="test_glm4_moe_e2e",
            callspec=SimpleNamespace(params={"case_name": name}),
        )
        for name in (*_CASES, *extra_cases)
    ] + [
        SimpleNamespace(
            originalname="test_unit_helper",
            callspec=SimpleNamespace(params={"case_name": name}),
        )
        for name in non_e2e_cases
    ]
    return SimpleNamespace(
        config=SimpleNamespace(getoption=options.__getitem__),
        session=SimpleNamespace(items=collected),
    )


def test_case_filter_intersects_the_glm4_moe_model_filter():
    english, chinese = _CASES
    request = request_for(["glm4_moe"], [english])
    _require_selected(english, request)
    with pytest.raises(pytest.skip.Exception):
        _require_selected(chinese, request)


def test_unmatched_case_filter_fails():
    with pytest.raises(pytest.fail.Exception, match="No collected E2E testcase"):
        _require_selected(next(iter(_CASES)), request_for([], ["unknown"]))


def test_non_e2e_item_cannot_satisfy_testcase_filter():
    with pytest.raises(pytest.fail.Exception, match="No collected E2E testcase"):
        _require_selected(
            next(iter(_CASES)), request_for([], ["unit-only"], non_e2e_cases=("unit-only",))
        )


def test_glm4_moe_model_cannot_select_another_familys_case():
    with pytest.raises(pytest.fail.Exception, match="No GLM-4 MoE testcase"):
        _require_selected(next(iter(_CASES)), request_for(["glm4_moe"], ["other"], ["other"]))


def test_disjoint_case_model_and_testcase_selectors_fail():
    english, chinese = _CASES
    with pytest.raises(pytest.fail.Exception, match="Empty intersection"):
        _require_selected(english, request_for([english], [chinese]))


def test_family_plus_case_model_selector_expands_union_before_intersecting():
    english, chinese = _CASES
    _require_selected(chinese, request_for(["glm4_moe", english], [chinese]))


def test_model_only_case_selector_fails_when_filtered_out_of_collected_items():
    english, chinese = _CASES
    options = {"--e2e-model": [english], "--e2e-testcase": [], "--e2e-models-file": None}
    only_chinese = [
        SimpleNamespace(
            originalname="test_glm4_moe_e2e",
            callspec=SimpleNamespace(params={"case_name": chinese}),
        )
    ]
    req = SimpleNamespace(
        config=SimpleNamespace(getoption=options.__getitem__),
        session=SimpleNamespace(items=only_chinese),
    )
    with pytest.raises(pytest.fail.Exception, match="No collected GLM-4 MoE testcase"):
        _require_selected(chinese, req)


def test_expected_answer_rejects_numeric_and_suffix_collisions():
    from families.glm4_moe.tests.test_e2e import _check_expected_answer

    english = _CASES["glm-4.5-air-english"]
    assert _check_expected_answer(" 42 can be represented", english)
    assert not _check_expected_answer(" 420 can be represented", english)
    assert not _check_expected_answer(" 42.5 can be represented", english)
    assert not _check_expected_answer(" 42x can be represented", english)

    chinese = _CASES["glm-4.5-air-chinese"]
    assert _check_expected_answer("花落知多少。\n\n首先", chinese)
    assert not _check_expected_answer("花落知多少。多字\n\n首先", chinese)
