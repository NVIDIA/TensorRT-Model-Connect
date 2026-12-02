# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.joyimage.model import _validate_tokenizer_model
from families.joyimage.rope import rotary_angles, text_angles
from families.joyimage.weights import read_json


def test_two_image_slots_have_independent_rotary_frame_coordinates():
    result = rotary_angles(2, 2, 3, (4, 4, 4), 100)
    assert result.shape == (12, 6)
    np.testing.assert_allclose(result[0], [0, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(result[5], [0, 0, 1, 0.1, 2, 0.2])
    np.testing.assert_allclose(result[6], [1, 0.1, 0, 0, 0, 0])
    np.testing.assert_allclose(result[11], [1, 0.1, 1, 0.1, 2, 0.2])


def test_qwen_text_positions_resume_after_largest_visual_coordinate():
    result = text_angles(10, 2, 2, 3, 8, 1.0, (2, 1, 1))
    np.testing.assert_array_equal(
        result,
        [
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [2, 2, 2, 2],
            [2, 2, 3, 2],
            [2, 2, 4, 2],
            [2, 3, 2, 2],
            [2, 3, 3, 2],
            [2, 3, 4, 2],
            [5, 5, 5, 5],
            [6, 6, 6, 6],
        ],
    )


def test_checkpoint_json_rejects_duplicate_keys(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"vision": {"patch_size": 16, "patch_size": 14}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JoyImage JSON key"):
        read_json(config)


@pytest.mark.parametrize(
    "override", [{"dropout": 0.1}, {"merges": ["a b"]}, {"byte_fallback": True}]
)
def test_builder_rejects_tokenizer_options_native_cannot_execute(override):
    model = {"type": "BPE", "merges": [["a", "b"]]} | override
    with pytest.raises(ValueError, match="JoyImage"):
        _validate_tokenizer_model(model, [])
