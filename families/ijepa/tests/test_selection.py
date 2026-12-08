# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for explicit E2E selection rules."""

from types import SimpleNamespace

import pytest

from .test_e2e import CASE, _missing_case_names, _selected_case_names


def test_named_family_rejects_unknown_case():
    with pytest.raises(pytest.UsageError, match="matches none"):
        _selected_case_names({"ijepa"}, {"other-case"})


def test_other_families_are_ignored():
    assert _selected_case_names({"another-family"}, {CASE["name"]}) == []
    assert _selected_case_names(set(), {"other-case"}) == []
    assert _selected_case_names({"ijepa"}, {CASE["name"]}) == [CASE["name"]]


def test_case_filter_distinguishes_other_families_from_typos():
    def item(name):
        return SimpleNamespace(
            originalname="test_e2e",
            callspec=SimpleNamespace(params={"case_name": name}),
        )

    assert _missing_case_names({"other-case"}, [item(None), item("other-case")]) == []
    assert _missing_case_names({"typo"}, [item(None), item("other-case")]) == ["typo"]
