# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-to-one detection comparisons for the YOLOS reference and SDK checks."""

import pytest

from families.yolos.tests import test_e2e

CASE = test_e2e.CASES["yolos-small"][2]


def _detection(x, *, label=3, score=0.9):
    return {"label": label, "score": score, "box": [x, 0, x + 12, 12]}


@pytest.mark.parametrize("second_label", [1, 3])
def test_duplicate_cannot_replace_another_detection(second_label):
    reference = [_detection(0), _detection(20, label=second_label)]
    with pytest.raises(AssertionError, match="one-to-one"):
        test_e2e._assert_parity([_detection(0), _detection(0)], reference, CASE)


@pytest.mark.parametrize("reverse", [False, True])
def test_overlapping_boxes_can_require_reassignment(monkeypatch, reverse):
    # The first prediction fits either reference, but the second only fits x=0.
    native = [_detection(1), _detection(0)]
    reference = [_detection(0), _detection(5)]
    if reverse:
        reference.reverse()
    pairs = []

    def record(label, actual, expected, checks):
        pairs.append((actual["box"][0], expected["box"][0]))

    monkeypatch.setattr(test_e2e, "record_reference_comparison", record)
    test_e2e._assert_parity(native, reference, CASE)
    assert sorted(pairs) == [(0, 0), (1, 5)]


def test_score_can_disambiguate_same_class_boxes():
    native = [_detection(0), _detection(1, score=0.7)]
    reference = [_detection(0, score=0.7), _detection(1)]
    test_e2e._assert_parity(native, reference, CASE)


@pytest.mark.parametrize("invalid", [_detection(0, label=1), _detection(5), _detection(0, score=0.7)])
def test_each_match_requires_label_iou_and_score(invalid):
    with pytest.raises(AssertionError):
        test_e2e._assert_parity([invalid], [_detection(0)], CASE)
