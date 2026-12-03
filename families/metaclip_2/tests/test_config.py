# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.metaclip_2.config import image_normalization, load_json


def test_duplicate_config_keys_are_rejected(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"text_config":{"eos_token_id":2,"eos_token_id":3}}')
    with pytest.raises(ValueError, match="duplicate"):
        load_json(path)


@pytest.mark.parametrize("bad_std", [1e-50, 1e50, "0.26", True, float("nan")])
def test_std_must_produce_finite_float32_pixels(bad_std):
    config = {
        "size": {"height": 224, "width": 224},
        "crop_size": {"height": 224, "width": 224},
        "image_processor_type": "CLIPImageProcessor",
        "do_center_crop": True,
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "do_resize": True,
        "resample": 3,
        "rescale_factor": 1 / 255,
        "image_mean": [0.48, 0.46, 0.41],
        "image_std": [0.27, bad_std, 0.28],
    }
    with pytest.raises(ValueError, match="image_std"):
        image_normalization(config, 224)


@pytest.mark.parametrize(
    "bad_pretokenizer", [None, {}, {"type": "Metaspace", "prepend_scheme": "never"}]
)
def test_tokenizer_requires_qualified_metaspace(tmp_path, bad_pretokenizer):
    from families.metaclip_2.config import tokenizer_data

    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps({"pre_tokenizer": bad_pretokenizer}))
    with pytest.raises(ValueError, match="Metaspace"):
        tokenizer_data(path, 901629)


def test_tokenizer_rejects_invalid_json_before_build(tmp_path):
    from families.metaclip_2.config import tokenizer_data

    path = tmp_path / "tokenizer.json"
    path.write_text("not JSON")
    with pytest.raises(ValueError, match="Expecting value"):
        tokenizer_data(path, 901629)


def test_layer_norm_epsilon_defaults_only_when_absent():
    from families.metaclip_2.config import tower

    config = {
        "model_type": "metaclip_2_text_model",
        "hidden_act": "gelu",
        "projection_dim": 384,
        "hidden_size": 384,
        "num_attention_heads": 6,
        "num_hidden_layers": 12,
        "intermediate_size": 1536,
    }
    assert tower(config, "text", 384).epsilon == pytest.approx(1e-5)
    with pytest.raises(ValueError, match="layer_norm_eps"):
        tower({**config, "layer_norm_eps": None}, "text", 384)


@pytest.mark.parametrize("setting", ["truncation", "padding"])
def test_tokenizer_rejects_left_padding_and_truncation(tmp_path, setting):
    from families.metaclip_2.config import tokenizer_data

    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps({setting: {"direction": "Left"}}))
    with pytest.raises(ValueError, match=f"right-sided tokenizer {setting}"):
        tokenizer_data(path, 901629)
