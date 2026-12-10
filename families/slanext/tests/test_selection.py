# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.slanext.tests.test_e2e import _selection_decision

INVENTORY = "slanext-wired-inventory"
SCHEDULE = "slanext-wired-schedule"


@pytest.mark.parametrize("models", [set(), {"slanext"}])
def test_selected_family_fails_when_a_requested_case_is_missing(models):
    with pytest.raises(ValueError, match="unknown-case"):
        _selection_decision(models, {"unknown-case"}, INVENTORY, {INVENTORY, SCHEDULE}, False)


def test_selection_respects_scope_and_other_families():
    collected = {INVENTORY, SCHEDULE, "external-case"}
    assert _selection_decision({"slanext"}, {INVENTORY}, INVENTORY, collected, False)
    assert not _selection_decision({"slanext"}, {SCHEDULE}, INVENTORY, collected, False)
    assert not _selection_decision(set(), {"external-case"}, INVENTORY, collected, False)
    with pytest.raises(ValueError, match="external-case"):
        _selection_decision({"slanext"}, {"external-case"}, INVENTORY, collected, False)


def test_conflicting_explicit_case_selectors_fail():
    with pytest.raises(ValueError, match=SCHEDULE):
        _selection_decision({INVENTORY}, {SCHEDULE}, INVENTORY, {INVENTORY, SCHEDULE}, False)
