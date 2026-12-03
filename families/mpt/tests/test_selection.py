# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.mpt.tests.test_e2e import _select


@pytest.mark.parametrize(
    "model,testcase",
    [("mpt", "another-family-case"), ("mpt-tiny-random-english", "mpt-tiny-random-unicode")],
)
def test_selected_model_fails_if_filters_disagree(model, testcase):
    options = {"--e2e-model": [model], "--e2e-testcase": [testcase], "--e2e-models-file": None}
    request = SimpleNamespace(
        config=SimpleNamespace(getoption=options.__getitem__),
        session=SimpleNamespace(items=[]),
    )
    with pytest.raises(pytest.fail.Exception, match="No selected MPT E2E testcase"):
        _select(request, "mpt-tiny-random-english")


def test_case_name_on_non_e2e_test_does_not_count_as_selection():
    options = {"--e2e-model": [], "--e2e-testcase": ["unrelated"], "--e2e-models-file": None}
    item = SimpleNamespace(
        originalname="test_config", callspec=SimpleNamespace(params={"case_name": "unrelated"})
    )
    request = SimpleNamespace(
        config=SimpleNamespace(getoption=options.__getitem__),
        session=SimpleNamespace(items=[item]),
    )
    try:
        with pytest.raises(pytest.fail.Exception, match="No selected MPT E2E testcase"):
            _select(request, "mpt-tiny-random-english")
    except pytest.skip.Exception:
        pytest.fail("A non-E2E test masked an invalid E2E case selector")
