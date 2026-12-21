# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.table_transformer.reference.validation import check_detection_parity


def test_table_transformer_detection_parity_checker():
    gate = {"min_iou": 0.90, "max_score_diff": 0.05}
    empty = {"boxes": [], "scores": [], "class_ids": []}
    assert check_detection_parity(empty, empty, gate)[0] is True
    native = {"boxes": [0.0, 0.0, 10.0, 10.0], "scores": [0.9], "class_ids": [2]}
    close = {"boxes": [0.0, 0.0, 10.0, 9.8], "scores": [0.88], "class_ids": [2]}
    wrong_cls = {"boxes": [0.0, 0.0, 10.0, 10.0], "scores": [0.9], "class_ids": [1]}
    assert check_detection_parity(close, native, gate)[0] is True
    assert check_detection_parity(wrong_cls, native, gate)[0] is False
    assert check_detection_parity({}, native, gate)[0] is None
