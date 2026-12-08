# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.got_ocr2.config import model_config, processor_config, tokenizer_config


def test_accepts_legacy_image_length_but_uses_projector_geometry():
    config = model_config({"model_type": "got_ocr2", "image_seq_length": 576, "vision_config": {"model_type": ""}})
    assert config["image_tokens"] == 256
    assert config["image_token_id"] == 151859


@pytest.mark.parametrize("config", [
    {"vision_config": {"patch_size": 32}},
    {"vision_config": {"use_rel_pos": False}},
    {"text_config": {"use_sliding_window": True}},
    {"text_config": {"layer_types": ["full_attention"] * 23 + ["sliding_attention"]}},
    {"text_config": {"layer_types": ["full_attention"] * 23}},
    {"text_config": {"num_attention_heads": 16.0}},
    {"text_config": {"rope_theta": float("inf")}},
    {"image_token_index": True},
    {"image_token_index": 151860},
])
def test_rejects_incompatible_configuration(config):
    text = {"hidden_size": 1024, "intermediate_size": 2816, "num_attention_heads": 16,
            "num_key_value_heads": 16, "num_hidden_layers": 24, "vocab_size": 151860,
            "tie_word_embeddings": True, "rope_theta": 1_000_000}
    expanded = {"model_type": "got_ocr2", **config, "text_config": {**text, **config.get("text_config", {})}}
    with pytest.raises(ValueError, match="incompatible"):
        model_config(expanded)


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


@pytest.mark.parametrize("types", [
    {"type": "linear", "factor": 2.0},
    {"rope_type": "linear", "factor": 2.0},
    {"type": "linear", "rope_type": "default"},
])
def test_rejects_scaled_rope_under_either_type_key(types):
    text = {"hidden_size": 1024, "intermediate_size": 2816, "num_attention_heads": 16,
            "num_key_value_heads": 16, "num_hidden_layers": 24, "vocab_size": 151860,
            "tie_word_embeddings": True}
    config = {"model_type": "got_ocr2", "text_config": text}
    for key in ("type", "rope_type"):
        text["rope_parameters"] = {key: "default", "rope_theta": 1_000_000}
        assert model_config(config)["image_tokens"] == 256
    text["rope_parameters"] = {**types, "rope_theta": 1_000_000}
    with pytest.raises(ValueError, match="incompatible .*type"):
        model_config(config)


def test_runtime_rejects_a_generation_override(tmp_path, monkeypatch):
    import json

    from families.got_ocr2.model import runtime_config

    (tmp_path / "config.json").write_text('{"model_type":"got_ocr2"}')
    processor = {"do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "do_resize": True,
                 "resample": 3, "size": {"height": 1024, "width": 1024},
                 "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "rescale_factor": 1 / 255}
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))
    (tmp_path / "generation_config.json").write_text('{"repetition_penalty":1.1}')
    monkeypatch.setattr("families.got_ocr2.model.prompt_tokens", lambda *_: ([1], [2], [151643, 151645]))
    with pytest.raises(ValueError, match="repetition_penalty"):
        runtime_config(tmp_path, 512)


@pytest.mark.parametrize("override", [
    {"decoder": {"type": "WordPiece"}},
    {"added_tokens": [{"id": 2, "special": False, "content": "<eos>"}]},
    {"added_tokens": [{"id": 1, "special": True, "content": "<eos>"}]},
    {"model": {"type": "BPE", "vocab": {"a": 0, "b": 0}}},
    {"model": {"type": "BPE", "vocab": {"a": 0, "埋": 1}}},
])
def test_builder_rejects_tokenizer_the_native_decoder_cannot_load(override):
    tokenizer = {"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}}, "decoder": {"type": "ByteLevel"},
                 "added_tokens": [{"id": 2, "special": True, "content": "<eos>"}]}
    tokenizer_config(tokenizer, 3)
    with pytest.raises(ValueError):
        tokenizer_config({**tokenizer, **override}, 3)
