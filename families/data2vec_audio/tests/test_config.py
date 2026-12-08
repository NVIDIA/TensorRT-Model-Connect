# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest


def test_weight_geometry():
    from families.data2vec_audio.config import expected_shapes

    shapes = expected_shapes()
    assert shapes["data2vec_audio.feature_extractor.conv_layers.0.conv.weight"] == (512, 1, 10)
    assert shapes["data2vec_audio.feature_extractor.conv_layers.6.layer_norm.weight"] == (512,)
    assert shapes["data2vec_audio.encoder.pos_conv_embed.layers.4.conv.weight"] == (768, 48, 19)
    assert "data2vec_audio.encoder.pos_conv_embed.layers.4.layer_norm.weight" not in shapes
    assert shapes["data2vec_audio.encoder.layers.11.feed_forward.output_dense.weight"] == (768, 3072)
    assert shapes["lm_head.weight"] == (32, 768)


def test_config_rejects_changed_layout(tmp_path):
    from families.data2vec_audio.config import CONFIG, load_config

    config = {**CONFIG, "conv_pos_kernel_size": 17}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="conv_pos_kernel_size"):
        load_config(tmp_path)


def test_fractional_number_is_not_an_integer(tmp_path):
    from families.data2vec_audio.config import CONFIG, load_config

    config = {**CONFIG, "hidden_size": 768.0}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="hidden_size"):
        load_config(tmp_path)
