# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.cohere.tests.test_e2e import _CASES, _require_selected


def request_for(models, cases, extra_cases=()):
    options = {"--e2e-model": models, "--e2e-testcase": cases, "--e2e-models-file": None}
    collected = [
        SimpleNamespace(callspec=SimpleNamespace(params={"case_name": name}))
        for name in (*_CASES, *extra_cases)
    ]
    return SimpleNamespace(
        config=SimpleNamespace(getoption=options.__getitem__),
        session=SimpleNamespace(items=collected),
    )


def test_case_filter_intersects_the_cohere_model_filter():
    english, chat = list(_CASES)[:2]
    request = request_for(["cohere"], [english])
    _require_selected(english, request)
    with pytest.raises(pytest.skip.Exception):
        _require_selected(chat, request)


def test_unmatched_case_filter_fails():
    with pytest.raises(pytest.fail.Exception, match="No collected E2E testcase"):
        _require_selected(next(iter(_CASES)), request_for([], ["unknown"]))


def test_cohere_model_cannot_select_another_familys_case():
    with pytest.raises(pytest.fail.Exception, match="No Cohere testcase"):
        _require_selected(next(iter(_CASES)), request_for(["cohere"], ["other"], ["other"]))
