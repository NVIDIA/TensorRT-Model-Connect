# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.hunyuan_video1_5.position import relative_buckets, rotary_angles, video_rotary_angles


def test_video_rotary_angles_match_diffusers_rope():
    import torch
    from diffusers.models.transformers.transformer_hunyuan_video15 import (
        HunyuanVideo15RotaryPosEmbed,
    )

    rope = HunyuanVideo15RotaryPosEmbed(
        patch_size=1, patch_size_t=1, rope_dim=[16, 56, 56], theta=256.0
    )
    dummy = torch.zeros(1, 32, 3, 4, 5)
    cos_ref, sin_ref = rope(dummy)
    angles = video_rotary_angles(3, 4, 5, (16, 56, 56), 256.0)
    cos = np.repeat(np.cos(angles), 2, axis=-1)
    sin = np.repeat(np.sin(angles), 2, axis=-1)
    np.testing.assert_allclose(cos, cos_ref.numpy(), rtol=0, atol=1e-6)
    np.testing.assert_allclose(sin, sin_ref.numpy(), rtol=0, atol=1e-6)


def test_relative_buckets_match_t5_attention():
    import torch
    from transformers.models.t5.modeling_t5 import T5Attention

    positions = torch.arange(256)
    expected = T5Attention._relative_position_bucket(
        positions[None, :] - positions[:, None],
        bidirectional=True,
        num_buckets=32,
        max_distance=128,
    )
    np.testing.assert_array_equal(relative_buckets(256, 32, 128), expected.numpy())


def test_position_helpers_reject_invalid_dimensions():
    with pytest.raises(ValueError):
        rotary_angles(np.arange(4), 3, 256.0)
    with pytest.raises(ValueError, match="rope_theta"):
        rotary_angles(np.arange(3), 32, 1e-50)
    with pytest.raises(ValueError, match="rope_theta"):
        rotary_angles(np.arange(3), 32, 1e40)
    with pytest.raises(ValueError):
        video_rotary_angles(0, 4, 4, (16, 56, 56), 256.0)
    with pytest.raises(ValueError):
        relative_buckets(0, 32, 128)
    with pytest.raises(ValueError):
        relative_buckets(8, 2, 128)
    with pytest.raises(ValueError):
        relative_buckets(8, 32, 8)
