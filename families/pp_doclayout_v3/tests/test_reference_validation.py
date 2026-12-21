# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PP-DocLayoutV3 qualification layout parity checking."""

from families.pp_doclayout_v3.reference.validation import check_layout_parity


def test_check_layout_parity_accepts_matching_boxes():
    native = {
        "boxes": [10.0, 20.0, 110.0, 220.0, 300.0, 50.0, 400.0, 150.0],
        "scores": [0.95, 0.82],
        "class_ids": [1, 3],
    }
    candidate = {
        "boxes": [301.0, 50.0, 400.0, 149.0, 10.5, 20.0, 110.0, 219.5],
        "scores": [0.81, 0.94],
        "class_ids": [3, 1],
    }
    ok, detail = check_layout_parity(candidate, native, {"min_iou": 0.90, "max_score_diff": 0.05})
    assert ok is True, detail


def test_check_layout_parity_rejects_mismatched_class_or_box():
    native = {"boxes": [0.0, 0.0, 100.0, 100.0], "scores": [0.9], "class_ids": [1]}
    bad_class = {"boxes": [0.0, 0.0, 100.0, 100.0], "scores": [0.9], "class_ids": [2]}
    bad_box = {"boxes": [60.0, 60.0, 160.0, 160.0], "scores": [0.9], "class_ids": [1]}
    assert check_layout_parity(bad_class, native, {})[0] is False
    assert check_layout_parity(bad_box, native, {"min_iou": 0.90})[0] is False
    assert check_layout_parity(None, native, {})[0] is None
