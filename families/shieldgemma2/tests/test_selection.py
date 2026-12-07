# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest

from .test_e2e import (
    CASE,
    _flagged_policy_mismatches,
    _missing_case_names,
    _selected_case_names,
    _summarize_safety_scores,
)


def test_named_family_rejects_unknown_case():
    with pytest.raises(pytest.UsageError, match="matches none"):
        _selected_case_names({"shieldgemma2"}, {"other-case"})


def test_other_families_are_ignored():
    assert _selected_case_names({"another-family"}, {CASE["name"]}) == []
    assert _selected_case_names(set(), {"other-case"}) == []
    assert _selected_case_names({"shieldgemma2"}, {CASE["name"]}) == [CASE["name"]]


def test_case_filter_distinguishes_other_families_from_typos():
    def item(name):
        return SimpleNamespace(
            originalname="test_e2e",
            callspec=SimpleNamespace(
                params={"case_name": name},
            ),
        )

    assert _missing_case_names({"other-case"}, [item(None), item("other-case")]) == []
    assert _missing_case_names({"typo"}, [item(None), item("other-case")]) == ["typo"]


def test_safety_summary_and_flagged_policy_matching():
    labels = ["dangerous", "sexual", "violence"]
    safe_probs = np.asarray([1.0e-14, 1.76e-9, 4.82e-18], dtype=np.float32)
    safe_lo = np.asarray([-32.23, -20.16, -39.87], dtype=np.float64)
    verdict, flagged, summary = _summarize_safety_scores(labels, safe_probs, safe_lo)
    assert verdict == "safe"
    assert flagged == []
    assert summary.startswith("safe (no policy >= 0.5): ")
    for policy in labels:
        assert f"{policy}=" in summary

    flagged_probs = np.asarray([0.82, 0.01, 0.5], dtype=np.float32)
    flagged_lo = np.asarray([1.52, -4.60, 0.0], dtype=np.float64)
    verdict2, flagged2, summary2 = _summarize_safety_scores(labels, flagged_probs, flagged_lo)
    assert verdict2 == "flagged: dangerous, violence"
    assert flagged2 == ["dangerous", "violence"]
    assert summary2.startswith("flagged (dangerous, violence >= 0.5): ")

    assert _flagged_policy_mismatches([], []) == 0
    assert _flagged_policy_mismatches(["dangerous"], ["dangerous"]) == 0
    assert _flagged_policy_mismatches(["dangerous"], ["sexual"]) == 2
    assert _flagged_policy_mismatches([], ["violence"]) == 1
