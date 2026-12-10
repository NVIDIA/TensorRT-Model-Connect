# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.videomt.config import load


@pytest.fixture
def checkpoint(tmp_path):
    config = {
        "model_type": "videomt",
        "architectures": ["VideomtForUniversalSegmentation"],
        "dtype": "float32",
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_hidden_layers": 3,
        "num_blocks": 2,
        "num_queries": 8,
        "num_register_tokens": 2,
        "num_upscale_blocks": 2,
        "image_size": 32,
        "patch_size": 8,
        "num_channels": 3,
        "mlp_ratio": 4,
        "layer_norm_eps": 1e-6,
        "hidden_act": "gelu",
        "use_swiglu_ffn": False,
        "id2label": {"0": "person", "1": "dog"},
    }
    processor = {
        "video_processor_type": "VideomtVideoProcessor",
        "size": {"height": 32, "width": 32},
        "resample": 2,
        "default_to_square": True,
        "do_center_crop": False,
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "do_resize": True,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
        "rescale_factor": 1.0 / 255,
    }

    def write(*, model=None, video=None):
        (tmp_path / "config.json").write_text(json.dumps(config | (model or {})))
        (tmp_path / "video_preprocessor_config.json").write_text(
            json.dumps(processor | (video or {}))
        )
        return tmp_path

    return write


def test_square_video_processor_config(checkpoint):
    config = load(checkpoint())
    assert config.grid_size == 4
    assert config.mask_size == 16
    assert config.labels == ("person", "dog")


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_type": "eomt"},
        {"dtype": "float16"},
        {"num_attention_heads": 3},
        {"patch_size": 7},
        {"num_blocks": 4},
        {"layer_norm_eps": 1e-80},
        {"id2label": {"0": "person", "2": "dog"}},
    ],
)
def test_rejects_incompatible_model(checkpoint, overrides):
    with pytest.raises(ValueError):
        load(checkpoint(model=overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"size": {"height": 32, "width": 31}},
        {"default_to_square": False},
        {"resample": 3},
        {"do_center_crop": True},
        {"image_std": [1.0, 1e-80, 1.0]},
    ],
)
def test_rejects_incompatible_processor(checkpoint, overrides):
    with pytest.raises(ValueError):
        load(checkpoint(video=overrides))
