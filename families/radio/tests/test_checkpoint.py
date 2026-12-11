# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest


def test_position_interpolation_keeps_aligned_endpoints():
    from families.radio.checkpoint import interpolate_positions

    table = np.arange(16, dtype=np.float32).reshape(1, 16, 1)
    expected = [[0, 1.5, 3], [6, 7.5, 9], [12, 13.5, 15]]
    np.testing.assert_array_equal(interpolate_positions(table, 3).reshape(3, 3), expected)


def test_position_table_requires_square_grid():
    from families.radio.checkpoint import interpolate_positions

    with pytest.raises(ValueError, match="square"):
        interpolate_positions(np.zeros((1, 6, 2), dtype=np.float32), 3)


def test_positions_match_pytorch_at_preferred_grid():
    from families.radio.checkpoint import interpolate_positions

    grid = 27
    columns = np.arange(128, dtype=np.float32) % 2
    table = np.tile(columns, 128).reshape(1, 128**2, 1)
    # PyTorch's CPU bilinear align_corners result for the alternating column ramp.
    expected = [0.65384674, 0.69230652, 0.61538696, 0.57692719, 0.76922607]
    row = interpolate_positions(table, grid).reshape(grid, grid)[0]
    np.testing.assert_allclose(row[[3, 6, 12, 21, 24]], expected, atol=1e-7, rtol=0)


def test_duplicate_checkpoint_key_is_rejected(tmp_path):
    from families.radio.checkpoint import load_checkpoint

    (tmp_path / "config.json").write_text('{"version": "other", "version": "radio_v2.1"}')
    with pytest.raises(ValueError, match="duplicate key: version"):
        load_checkpoint(tmp_path)


def test_float_preferred_resolution_is_rejected():
    from families.radio.checkpoint import validate_config

    config = {
        "architectures": ["RADIOModel"],
        "version": "radio_v2.1",
        "patch_size": 16,
        "max_resolution": 2048,
        "preferred_resolution": [432.0, 432.0],
        "adaptor_names": None,
        "vitdet_window_size": None,
        "args": {
            "model": "vit_huge_patch16_224_mlpnorm",
            "pretrained": False,
            "model_norm": False,
            "cls_token_per_teacher": True,
            "cpe_max_size": 2048,
            "register_multiple": 16,
            "spectral_reparam": False,
            "model_kwargs": {},
            "in_chans": None,
            "input_size": None,
            "initial_checkpoint": "",
            "dtype": "float32",
        },
    }
    with pytest.raises(ValueError, match="released"):
        validate_config(config)


@pytest.mark.parametrize(("mean", "std"), [(-0.01, 0.2), (0.5, 1.1), (0.5, 0.0)])
def test_input_conditioner_rejects_invalid_rgb_statistics(mean, std):
    from families.radio.checkpoint import validate_input_conditioner

    with pytest.raises(ValueError, match="conditioning"):
        validate_input_conditioner(np.full(3, mean), np.full(3, std))
