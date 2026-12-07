# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from .test_e2e import _require_selected


def _request(test_name):
    item = SimpleNamespace(name=test_name, callspec=SimpleNamespace(params={"case_name": "other"}))
    return SimpleNamespace(
        config=SimpleNamespace(getoption=lambda _: ["other"]),
        session=SimpleNamespace(items=[item]),
    )


def test_unrelated_case_parameter_does_not_own_e2e_selection():
    try:
        with pytest.raises(pytest.fail.Exception, match="No collected E2E testcase"):
            _require_selected(None, _request("test_config[other]"))
    except pytest.skip.Exception:
        pytest.fail("an unrelated host testcase caused an unknown E2E selector to be skipped")


def test_valid_sibling_test_owns_e2e_selection():
    with pytest.raises(pytest.skip.Exception, match="another family owns"):
        _require_selected(None, _request("test_sibling_e2e[other]"))
