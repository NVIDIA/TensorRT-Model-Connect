# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.qianfan_ocr.checkpoint import load_config, parse_config, validate_tokenizer, weight_shapes


def _metadata():
    model = {
        "model_type": "qianfan_ocr",
        "architectures": ["QianfanOCRForConditionalGeneration"],
        "downsample_ratio": 0.5,
        "image_token_id": 9,
        "eos_token_id": 7,
        "text_config": {
            "model_type": "qwen3",
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "num_hidden_layers": 2,
            "vocab_size": 32,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5e6,
            "max_position_embeddings": 4096,
        },
        "vision_config": {
            "model_type": "qianfan_ocr_vision",
            "image_size": 8,
            "patch_size": 2,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "layer_norm_eps": 1e-6,
        },
    }
    image = {
        "image_processor_type": "GotOcr2ImageProcessor",
        "size": {"width": 8, "height": 8},
        "max_patches": 12,
        "min_patches": 1,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
        "resample": 3,
        "rescale_factor": 1 / 255,
    }
    processor = {"image_seq_length": 4, "start_image_token": "<img>",
                 "end_image_token": "</img>", "context_image_token": "<IMG_CONTEXT>"}
    return model, image, processor, {}


def test_geometry_matches_projected_tokens():
    config = parse_config(*_metadata())
    assert config.vision.image_tokens == 4
    assert config.text.head_dim == 4
    assert config.image.max_tiles == 12
    assert config.eos_token_ids == (7,)


@pytest.mark.parametrize(("block", "key", "value"), [
    ("text_config", "head_dim", True),
    ("text_config", "num_key_value_heads", 3),
    ("text_config", "rope_theta", float("inf")),
    ("text_config", "rope_theta", 1e300),
    ("text_config", "rms_norm_eps", 1e-50),
    ("text_config", "rope_scaling", {"rope_type": "yarn"}),
    ("text_config", "max_position_embeddings", 32769),
    ("text_config", "head_dim", 514),
    ("text_config", "hidden_size", 16385),
    ("vision_config", "patch_size", 4.0),
    ("vision_config", "image_size", 6),
    ("vision_config", "norm_type", None),
])
def test_rejects_incompatible_checkpoint(block, key, value):
    model, *rest = _metadata()
    model[block][key] = value
    with pytest.raises(ValueError, match=key):
        parse_config(model, *rest)


def test_rejects_context_token_geometry_mismatch():
    model, image, processor, generation = _metadata()
    processor["image_seq_length"] = 16
    with pytest.raises(ValueError, match="image_seq_length"):
        parse_config(model, image, processor, generation)


@pytest.mark.parametrize(("key", "value"), [("image_mean", 1e38), ("image_std", 1e-50)])
def test_image_normalization_matches_float32_range(key, value):
    model, image, processor, generation = _metadata()
    image[key][0] = value
    with pytest.raises(ValueError, match=key):
        parse_config(model, image, processor, generation)


def test_image_range_accounts_for_normalization_division():
    model, image, processor, generation = _metadata()
    image["image_mean"][0], image["image_std"][0] = 1e30, 1.2e-38
    with pytest.raises(ValueError, match="image normalization range"):
        parse_config(model, image, processor, generation)


def test_checkpoint_json_rejects_duplicate_keys(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type":"qwen3","model_type":"qianfan_ocr"}')
    with pytest.raises(ValueError, match="duplicate key.*model_type"):
        load_config(tmp_path)


def test_checkpoint_shapes_account_for_gqa_projection_and_projector():
    config = parse_config(*_metadata())
    shapes = weight_shapes(config)
    prefix = "language_model.model.layers.0.self_attn"
    assert shapes[f"{prefix}.q_proj.weight"] == (8, 8)
    assert shapes[f"{prefix}.k_proj.weight"] == (4, 8)
    assert shapes[f"{prefix}.q_norm.weight"] == (4,)
    assert shapes["vision_model.encoder.layers.0.attn.qkv.weight"] == (24, 8)
    assert shapes["mlp1.1.weight"] == (8, 32)


def test_tokenizer_must_supply_the_configured_context_id(tmp_path):
    config = parse_config(*_metadata())
    file = tmp_path / "tokenizer.json"
    file.write_text('{"model":{"vocab":{"a":0}},"added_tokens":[{"id":8,"content":"<IMG_CONTEXT>"}]}')
    with pytest.raises(ValueError, match="context token"):
        validate_tokenizer(file, config)
