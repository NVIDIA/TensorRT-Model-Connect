# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.vitpose.reference.validation import check_keypoint_parity


def test_vitpose_keypoint_parity_checker():
    gate = {"max_pixel_error": 2.0, "max_score_error": 0.02}
    native = {"points": [10.0, 20.0, 30.0, 40.0], "scores": [0.9, 0.8], "labels": ["nose", "left_eye"]}
    close = {"points": [10.5, 20.5, 30.0, 40.0], "scores": [0.89, 0.81], "labels": ["nose", "left_eye"]}
    far = {"points": [15.0, 20.0, 30.0, 40.0], "scores": [0.9, 0.8], "labels": ["nose", "left_eye"]}
    assert check_keypoint_parity(close, native, gate)[0] is True
    assert check_keypoint_parity(far, native, gate)[0] is False
    assert check_keypoint_parity({}, native, gate)[0] is None
