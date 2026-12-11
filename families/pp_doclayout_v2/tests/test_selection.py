# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.pp_doclayout_v2.tests.conftest import pytest_collection_finish


def _session(options, *cases):
    items = [
        SimpleNamespace(
            name=f"test_e2e[{name}]",
            callspec=SimpleNamespace(params={"case_name": name}),
            get_closest_marker=lambda name: None,
        )
        for name in cases
    ]
    return SimpleNamespace(config=SimpleNamespace(getoption=options.get), items=items)


def test_testcase_only_rejects_an_unknown_case():
    with pytest.raises(pytest.UsageError, match="misspelled"):
        pytest_collection_finish(_session({"--e2e-testcase": ["misspelled"]}, "known"))


def test_testcase_only_accepts_a_case_collected_by_another_family():
    pytest_collection_finish(
        _session({"--e2e-testcase": ["other-family-case"]}, "other-family-case")
    )


@pytest.mark.parametrize("option", ["--e2e-model", "--e2e-models-file"])
def test_model_selectors_leave_validation_to_the_case_selector(option):
    pytest_collection_finish(_session({"--e2e-testcase": ["case"], option: "selected"}))


def test_no_explicit_testcase_is_a_noop():
    pytest_collection_finish(_session({}))


def test_testcase_only_ignores_matching_non_e2e_items():
    session = _session({"--e2e-testcase": ["misspelled"]}, "misspelled")
    session.items[0].name = "test_unit[misspelled]"
    with pytest.raises(pytest.UsageError, match="misspelled"):
        pytest_collection_finish(session)
