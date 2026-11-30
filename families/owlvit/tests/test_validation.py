# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.owlvit.tests.test_e2e import _assert_parity


@pytest.mark.parametrize("side", ["native", "reference"])
@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_scores_cannot_pass_box_parity(side, score):
    native = {
        "boxes": [0, 0, 1, 1],
        "scores": [0.5],
        "labels": ["cat"],
        "box_format": "xyxy",
        "coordinate_space": "original_image_pixels",
    }
    reference = [{"box": [0, 0, 1, 1], "score": 0.5, "label": "cat"}]
    if side == "native":
        native["scores"][0] = score
    else:
        reference[0]["score"] = score
    with pytest.raises(AssertionError, match="scores must be finite"):
        _assert_parity(native, reference, {"prompt": "cat"})


def test_older_torch_is_rejected_before_checkpoint_loading(tmp_path, monkeypatch):
    import torch
    from families.owlvit.model import _load

    monkeypatch.setattr(torch, "__version__", "2.9.1")
    monkeypatch.setattr(torch, "load", lambda *_a, **_k: pytest.fail("Unsafe loader was invoked"))
    with pytest.raises(RuntimeError, match="torch>=2.10.0"):
        _load(tmp_path)


def test_box_matching_is_independent_of_greedy_order():
    native = dict(
        boxes=[3, 0, 13, 10, 0, 0, 10, 10],
        scores=[0.5, 0.5],
        labels=["cat", "cat"],
        box_format="xyxy",
        coordinate_space="original_image_pixels",
    )
    reference = [
        dict(box=[2, 0, 12, 10], score=0.5, label="cat"),
        dict(box=[6, 0, 16, 10], score=0.5, label="cat"),
    ]
    assert _assert_parity(native, reference, {"prompt": "cat"})["worst_iou"] >= 0.5
    native["boxes"] = [100, 0, 110, 10, 200, 0, 210, 10]
    with pytest.raises(AssertionError, match="complete"):
        _assert_parity(native, reference, {"prompt": "cat"})


@pytest.mark.parametrize(
    "mean,std",
    [
        ([0, 0, float("nan")], [1, 1, 1]),
        ([0, 0, 0], [1, 0, 1]),
        ([0, 0, 0], [1, 1e-60, 1]),
        ([1e40, 0, 0], [1, 1, 1]),
    ],
)
def test_statistics_must_be_usable_as_float32(mean, std):
    from families.owlvit.config import _validate_image_statistics

    with pytest.raises(ValueError, match="FP32"):
        _validate_image_statistics(mean, std)
