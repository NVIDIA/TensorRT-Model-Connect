# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.got_ocr2.config import model_config, processor_config


def test_accepts_legacy_image_length_but_uses_projector_geometry():
    config = model_config({"model_type": "got_ocr2", "image_seq_length": 576, "vision_config": {"model_type": ""}})
    assert config["image_tokens"] == 256
    assert config["image_token_id"] == 151859


@pytest.mark.parametrize("config", [
    {"vision_config": {"patch_size": 32}},
    {"vision_config": {"use_rel_pos": False}},
    {"text_config": {"use_sliding_window": True}},
    {"text_config": {"num_attention_heads": 16.0}},
    {"text_config": {"rope_theta": float("inf")}},
    {"image_token_index": True},
    {"image_token_index": 151860},
])
def test_rejects_incompatible_configuration(config):
    with pytest.raises(ValueError):
        model_config({"model_type": "got_ocr2", **config})


def test_processor_uses_fixed_rgb_clip_normalization():
    config = {"do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "do_resize": True,
              "resample": 3, "size": {"height": 1024, "width": 1024},
              "image_mean": [0.48145466, 0.4578275, 0.40821073],
              "image_std": [0.26862954, 0.26130258, 0.27577711], "rescale_factor": 1 / 255}
    assert processor_config(config) == {name: config[name] for name in ("image_mean", "image_std", "rescale_factor")}
    config["image_std"][2] = 1e-40
    with pytest.raises(ValueError):
        processor_config(config)



def test_text_override_cannot_fall_back_to_qwen2_rope_defaults():
    text = {"hidden_size": 1024, "intermediate_size": 2816, "num_attention_heads": 16,
            "num_key_value_heads": 16, "num_hidden_layers": 24, "vocab_size": 151860,
            "tie_word_embeddings": True}
    with pytest.raises(ValueError, match="RoPE"):
        model_config({"model_type": "got_ocr2", "text_config": text})
    text["rope_parameters"] = {"rope_type": "default", "rope_theta": 1_000_000}
    assert model_config({"model_type": "got_ocr2", "text_config": text})["image_tokens"] == 256
