# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.cosmos2_5 import denoiser_weights as weights


def test_transformer_layout_has_28_blocks_and_an_output_projection():
    shapes = weights.transformer_shapes()
    assert len(shapes) == 711
    assert shapes["patch_embed.proj.weight"] == (2048, 72)
    assert shapes["transformer_blocks.27.attn2.to_k.weight"] == (2048, 1024)
    assert shapes["proj_out.weight"] == (64, 2048)


def test_controlnet_layout_has_four_projections_and_one_input_blend():
    shapes = weights.controlnet_shapes()
    assert len(shapes) == 119
    assert shapes["patch_embed.proj.weight"] == (2048, 520)
    assert shapes["patch_embed_base.proj.weight"] == (2048, 72)
    assert shapes["control_blocks.0.before_proj.bias"] == (2048,)
    assert shapes["control_blocks.3.after_proj.weight"] == (2048, 2048)
    assert "control_blocks.3.before_proj.weight" not in shapes


@pytest.mark.parametrize(
    ("metadata", "error"),
    [
        ({}, "Missing tensor velocity"),
        ({"velocity": ((2, 4), "BF16")}, "shape"),
        ({"velocity": ((4, 2), "F16")}, "dtype"),
    ],
)
def test_metadata_refuses_missing_transposed_or_wrong_precision_weights(metadata, error):
    with pytest.raises(ValueError, match=error):
        weights.validate_tensors({"velocity": (4, 2)}, metadata)
