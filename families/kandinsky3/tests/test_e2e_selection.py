# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.kandinsky3.tests.test_e2e import (
    CASES,
    FAMILY_PATH,
    _require_another_selected_case,
    pytest_generate_tests,
)


@pytest.mark.parametrize("models", [[], ["kandinsky3"]])
def test_local_selector_errors_on_unknown_case(models):
    options = {"--e2e-model": models, "--e2e-testcase": ["no-such-case"]}
    config = SimpleNamespace(args=[str(FAMILY_PATH)], getoption=options.get)
    metafunc = SimpleNamespace(
        fixturenames=("case_name",), config=config, parametrize=lambda *_: None
    )
    with pytest.raises(pytest.UsageError, match="unknown or incompatible case"):
        pytest_generate_tests(metafunc)


def test_explicit_comma_separated_cases_are_collected():
    calls = []
    options = {"--e2e-model": ["kandinsky3"], "--e2e-testcase": [",".join(CASES)]}
    config = SimpleNamespace(args=[str(FAMILY_PATH)], getoption=options.get)
    metafunc = SimpleNamespace(
        fixturenames=("case_name",),
        config=config,
        parametrize=lambda name, values: calls.append((name, values)),
    )
    pytest_generate_tests(metafunc)
    assert calls == [("case_name", list(CASES))]


def test_shared_collection_does_not_reject_another_familys_case(tmp_path):
    calls = []
    options = {"--e2e-testcase": ["other-family-case"]}
    config = SimpleNamespace(args=[str(tmp_path)], getoption=options.get)
    metafunc = SimpleNamespace(
        fixturenames=("case_name",),
        config=config,
        parametrize=lambda name, values: calls.append((name, values)),
    )
    pytest_generate_tests(metafunc)
    assert calls == [("case_name", [None])]
    item = SimpleNamespace(
        originalname="test_other_e2e",
        callspec=SimpleNamespace(
            params={
                "case_name": "other-family-case",
            }
        ),
    )
    request = SimpleNamespace(config=config, session=SimpleNamespace(items=[item]))
    with pytest.raises(pytest.skip.Exception, match="another family"):
        _require_another_selected_case(request)
    request.session.items = []
    with pytest.raises(pytest.fail.Exception, match="does not match any collected"):
        _require_another_selected_case(request)
