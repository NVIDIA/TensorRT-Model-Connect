# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.pp_doclayout_v2.tests.validation import compare_regions


def _region(box, label=22, score=0.9):
    return {"box": box, "score": score, "label": label}


@pytest.fixture
def document_regions():
    return [
        _region([15, 10, 140, 42], label=6),
        _region([15, 80, 130, 116]),
        _region([15, 140, 135, 180]),
    ]


def test_reference_agreement_checks_boxes_labels_scores_and_order(document_regions):
    checks = compare_regions(document_regions, document_regions, ordered=True)
    assert len(checks) == 5
    assert all(check["passed"] for check in checks)


def test_wrong_reading_order_fails_only_the_ordered_comparison(document_regions):
    swapped = [document_regions[1], document_regions[0], document_regions[2]]
    assert all(
        check["passed"] for check in compare_regions(swapped, document_regions, ordered=False)
    )
    assert any(
        not check["passed"] for check in compare_regions(swapped, document_regions, ordered=True)
    )


def test_empty_outputs_cannot_pass():
    assert any(not check["passed"] for check in compare_regions([], [], ordered=True))


def test_nonfinite_score_is_rejected(document_regions):
    broken = [*document_regions]
    broken[1] = {**broken[1], "score": float("nan")}
    with pytest.raises(ValueError, match="score"):
        compare_regions(broken, document_regions, ordered=True)


def test_unordered_matching_reassigns_an_ambiguous_box(document_regions):
    first = _region([0, 0, 100, 100])
    second = _region([8, 0, 108, 100])
    ambiguous = _region([4, 0, 104, 100])
    native = [ambiguous, first, document_regions[0]]
    reference = [first, second, document_regions[0]]
    assert all(check["passed"] for check in compare_regions(native, reference, ordered=False))
