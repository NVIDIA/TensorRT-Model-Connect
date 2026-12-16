# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from .test_e2e import _missing_case_names, _selected_case_names


def test_two_inconsistent_case_selectors_fail():
    with pytest.raises(pytest.UsageError, match="matches no BEiT testcase"):
        _selected_case_names({"dit-base-rvlcdip-invoice"}, {"dit-base-rvlcdip-letter"})


def test_a_case_owned_by_another_family_is_not_reported_missing():
    def item(originalname, case_name):
        return SimpleNamespace(
            originalname=originalname, callspec=SimpleNamespace(params={"case_name": case_name})
        )

    collected = [
        item("test_e2e", None),
        item("test_official_checkpoint_e2e", "another-family-case"),
        item("test_shared_unit_helper", "not-an-e2e-case"),
    ]
    assert _missing_case_names({"another-family-case", "not-an-e2e-case"}, collected) == [
        "not-an-e2e-case"
    ]
