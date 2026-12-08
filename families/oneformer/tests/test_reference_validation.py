# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.oneformer.reference.validation import check_semantic_mask_parity


def test_oneformer_semantic_mask_parity_checker():
    gate = {"min_pixel_accuracy": 0.75}
    native = {"height": 2, "width": 2, "mask": [0, 1, 2, 3]}
    assert check_semantic_mask_parity(native, native, gate)[0] is True
    assert check_semantic_mask_parity({"height": 2, "width": 2, "mask": [0, 1, 2, 0]}, native, gate)[0] is True
    assert check_semantic_mask_parity({"height": 2, "width": 2, "mask": [0, 1, 0, 0]}, native, gate)[0] is False
    assert check_semantic_mask_parity({"height": 1, "width": 4, "mask": [0, 1, 2, 3]}, native, gate)[0] is False
    assert check_semantic_mask_parity({}, native, gate)[0] is None
