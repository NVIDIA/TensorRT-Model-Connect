# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.llava_next.config import ModelConfig
from families.llava_next.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def checkpoint_config():
    return {
        "model_type": "llava_next",
        "architectures": ["LlavaNextForConditionalGeneration"],
        "text_config": {
            "model_type": "mistral",
            "rope_theta": 1e6,
            "sliding_window": None,
            "max_position_embeddings": 32768,
            "vocab_size": 32064,
        },
        "vision_config": {
            "model_type": "clip_vision_model",
            "image_size": 336,
            "patch_size": 14,
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_attention_heads": 16,
            "num_hidden_layers": 24,
        },
        "image_token_index": 32000,
        "image_grid_pinpoints": [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]],
        "use_image_newline_parameter": True,
    }


def test_scope_and_defaults():
    raw = checkpoint_config()
    metadata = ModelMetadata(config=raw, model_index={})
    family, support = resolve_family(metadata)
    assert family == "llava_next"
    assert support.default_task == "images_text_to_text"
    assert support.tasks == ("images_text_to_text",)
    cfg = ModelConfig.parse(raw)
    assert (cfg.hidden, cfg.layers, cfg.heads, cfg.kv_heads, cfg.dim) == (4096, 32, 32, 8, 128)
    assert cfg.rope_theta == 1e6
    assert cfg.maximum_image_tokens == 2928
    raw["text_config"]["model_type"] = "llama"
    assert describe(ModelMetadata(config=raw, model_index={})) is None


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        ({"sliding_window": 4096}, "full-context"),
        ({"rope_theta": float("inf")}, "rope_theta"),
        ({"rope_parameters": {"rope_type": "linear"}}, "unscaled"),
        ({"num_attention_heads": 32.0}, "num_attention_heads"),
        ({"num_key_value_heads": 7}, "attention dimensions"),
        ({"head_dim": 127}, "attention dimensions"),
        ({"rms_norm_eps": 1e-100}, "rms_norm_eps"),
    ],
)
def test_invalid_decoder_config(updates, match):
    raw = checkpoint_config()
    raw["text_config"].update(updates)
    with pytest.raises(ValueError, match=match):
        ModelConfig.parse(raw)


@pytest.mark.parametrize("requested", [0, 3072.0, True, 2943, 4097])
def test_context_rejects_explicit_invalid_values(requested):
    from families.llava_next.model import sequence_length

    config = ModelConfig.parse(checkpoint_config())
    with pytest.raises(ValueError, match="context"):
        sequence_length(requested, config)
    assert sequence_length(None, config) == 4096
    assert sequence_length(3072, config) == 3072


@pytest.mark.parametrize("invalid_id", [32064, 1.0, True, -1])
def test_added_ids_fit_embedding_rows(invalid_id):
    from families.llava_next.model import _check_special_tokens

    with pytest.raises(ValueError, match="outside the embedding table"):
        _check_special_tokens([{"id": invalid_id, "content": "<image>"}], {"<s>": 1}, 32064)


def test_builder_rejects_non_special_added_token():
    from families.llava_next.model import _check_special_tokens

    with pytest.raises(ValueError, match="added token"):
        _check_special_tokens(
            [{"id": 2, "content": "<image>", "special": False}], {"<unk>": 0, "<s>": 1}, 32064
        )


@pytest.mark.parametrize("rule", ["a b c", "a x", "b a", ["a", "b"]])
def test_builder_rejects_bad_merges(rule):
    from families.llava_next.model import _check_merges

    with pytest.raises(ValueError, match="merges|BPE merge"):
        _check_merges([rule], {"a": 0, "b": 1, "ab": 2}, set())


@pytest.mark.parametrize(("literal", "index"), [("<image>", 7), ("</s>", 3)])
def test_checkpoint_control_token_ids(literal, index):
    from families.llava_next.model import _check_control_tokens

    pieces = {"<s>": 1, "</s>": 2, "<image>": 8}
    _check_control_tokens(pieces, set(pieces), 8, 2)
    pieces[literal] = index
    with pytest.raises(ValueError, match="invalid control token"):
        _check_control_tokens(pieces, set(pieces), 8, 2)


@pytest.mark.parametrize(
    "alias",
    [
        {"type": "linear", "factor": 2},
        {"rope_type": "default", "rope_theta": 30000},
        {"rope_type": "default", "type": "linear"},
    ],
)
def test_conflicting_legacy_rope_configuration_is_rejected(alias):
    raw = checkpoint_config()
    raw["text_config"]["rope_parameters"] = {"rope_type": "default", "rope_theta": 1e6}
    raw["text_config"]["rope_scaling"] = alias
    with pytest.raises(ValueError, match="RoPE"):
        ModelConfig.parse(raw)


def test_nested_grid_dimensions_must_be_integers():
    raw = checkpoint_config()
    raw["image_grid_pinpoints"][0][0] = 336.0
    with pytest.raises(ValueError, match="image_grid_pinpoints"):
        ModelConfig.parse(raw)


@pytest.mark.parametrize(
    "name",
    [
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_hidden_layers",
        "image_size",
        "patch_size",
    ],
)
def test_clip_architecture_fields_are_required(name):
    raw = checkpoint_config()
    del raw["vision_config"][name]
    with pytest.raises(ValueError, match=name):
        ModelConfig.parse(raw)


def test_tokenizer_rejects_truncation():
    from families.llava_next.model import check_tokenizer

    with pytest.raises(ValueError, match="untruncated"):
        check_tokenizer({"truncation": {"max_length": 4}}, 32064, 32000, 2)


@pytest.mark.parametrize(
    "field,value",
    [
        ("strategy", {"Fixed": 4}),
        ("pad_to_multiple_of", 4),
        ("pad_id", 32000),
    ],
)
def test_tokenizer_accepts_only_inert_single_sequence_padding(field, value):
    from families.llava_next.model import _check_padding

    padding = {
        "strategy": "BatchLongest",
        "direction": "Left",
        "pad_to_multiple_of": None,
        "pad_id": 32001,
        "pad_type_id": 0,
        "pad_token": "<pad>",
    }
    pieces, special = {"<pad>": 32001}, {"<pad>"}
    _check_padding(padding, pieces, special)
    padding[field] = value
    with pytest.raises(ValueError, match="tokenizer padding"):
        _check_padding(padding, pieces, special)


@pytest.mark.parametrize(
    "field,value",
    [
        ("processor_class", "LlavaProcessor"),
        ("patch_size", 16),
        ("num_additional_image_tokens", True),
        ("vision_feature_select_strategy", "full"),
        ("image_token", "<other>"),
    ],
)
def test_prompt_processor_matches_native_feature_contract(field, value):
    from families.llava_next.config import check_processor

    processor = {
        "processor_class": "LlavaNextProcessor",
        "patch_size": 14,
        "num_additional_image_tokens": 1,
        "vision_feature_select_strategy": "default",
        "image_token": "<image>",
    }
    check_processor(processor)
    processor[field] = value
    with pytest.raises(ValueError, match=field):
        check_processor(processor)
