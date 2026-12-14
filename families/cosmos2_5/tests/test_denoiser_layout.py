# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.cosmos2_5 import denoiser_layout as layout


def test_input_packing_uses_channel_before_patch_offsets():
    contract = layout.LatentLayout(2, 4, 6)
    assert contract.patch_input(18) == (1, 18, 2, 2, 2, 3, 2)
    assert layout.PATCH_INPUT_PERMUTATION == (0, 2, 3, 5, 1, 4, 6)
    assert contract.patch_rows(18) == (12, 72)
    assert contract.patch_rows(130) == (12, 520)


def test_velocity_projection_uses_patch_offsets_before_channel():
    contract = layout.LatentLayout(2, 4, 6)
    assert contract.velocity_rows == (1, 2, 2, 3, 2, 2, 16)
    assert layout.VELOCITY_PERMUTATION == (0, 6, 1, 2, 4, 3, 5)
    assert contract.velocity_shape == (1, 16, 2, 4, 6)


@pytest.mark.parametrize("shape", [(0, 4, 6), (2, 3, 6), (2, 4, 5), (129, 4, 6), (2, 242, 6)])
def test_layout_refuses_shapes_outside_the_checkpoint_rope_extent(shape):
    with pytest.raises(ValueError, match="latent shape"):
        layout.LatentLayout(*shape)


def test_controlnet_residual_indices_match_the_four_checkpoint_blocks():
    assert layout.CONTROL_RESIDUAL_BLOCKS == (0, 7, 14, 21)
