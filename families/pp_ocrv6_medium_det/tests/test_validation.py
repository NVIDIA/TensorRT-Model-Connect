# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.pp_ocrv6_medium_det.tests.test_e2e import _comparison


def test_reference_checks_detect_geometry_score_and_count_errors():
    boxes = [
        {"box": [20, 10 + i * 30, 100, 30 + i * 30], "label": 0, "score": 0.9} for i in range(3)
    ]
    assert all(check["passed"] for check in _comparison(boxes, boxes))
    shifted = {**boxes[0], "box": [20, 15, 100, 35], "score": 0.88}
    errors = {
        check["name"] for check in _comparison([shifted, *boxes[1:]], boxes) if not check["passed"]
    }
    assert errors == {"box_0_iou", "box_0_score_error"}
    assert not _comparison(boxes[:-1], boxes)[0]["passed"]

    extra = {**boxes[0], "box": [110, 10, 140, 30]}
    assert {
        check["name"] for check in _comparison([*boxes, extra], boxes) if not check["passed"]
    } == {"detection_count"}
