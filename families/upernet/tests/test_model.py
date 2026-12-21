# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest

from families.upernet.model import adaptive_bins, preprocessing, validate_config


def test_adaptive_pooling_keeps_overlapping_bins():
    assert adaptive_bins(16, 3) == [(0, 6), (5, 11), (10, 16)]
    assert adaptive_bins(3, 6) == [(0, 1), (0, 1), (1, 2), (1, 2), (2, 3), (2, 3)]
    with pytest.raises(ValueError):
        adaptive_bins(0, 3)


def test_configuration_rejects_other_backbones_and_framing():
    config = {"model_type": "upernet", "backbone_config": {"model_type": "convnext"}}
    with pytest.raises(ValueError, match="Swin"):
        validate_config(config)
    processor = {"do_resize": True, "do_rescale": True, "do_normalize": True,
        "resample": 2, "rescale_factor": 1 / 255, "size": {"height": 512, "width": 512},
        "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]}
    assert preprocessing(processor) == (512, 512)
    invalid = copy.deepcopy(processor)
    invalid["resample"] = 3
    with pytest.raises(NotImplementedError):
        preprocessing(invalid)
    invalid = copy.deepcopy(processor)
    invalid["image_std"][0] = 0
    with pytest.raises(ValueError):
        preprocessing(invalid)
