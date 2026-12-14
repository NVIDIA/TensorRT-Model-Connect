# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for Video-LLaVA configuration, preprocessor, tokenizer, and weight schema."""

from __future__ import annotations

import json

import pytest

from families.video_llava.checkpoint import CheckpointWeights, expected_shapes
from families.video_llava.config import (
    OPENAI_CLIP_MEAN,
    OPENAI_CLIP_STD,
    ModelConfig,
    parse_preprocessor,
)
from families.video_llava.tokenizer_config import validate_tokenizer


@pytest.fixture
def document():
    return {
        "architectures": ["VideoLlavaForConditionalGeneration"],
        "model_type": "video_llava",
        "image_token_index": 32000,
        "video_token_index": 32001,
        "projector_hidden_act": "gelu",
        "vision_feature_layer": -2,
        "vision_feature_select_strategy": "default",
        "vision_config": {
            "model_type": "clip_vision_model",
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_attention_heads": 16,
            "num_hidden_layers": 24,
            "patch_size": 14,
            "projection_dim": 768,
            "vocab_size": 32000,
        },
        "text_config": {
            "model_type": "llama",
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-5,
            "vocab_size": 32064,
        },
    }


@pytest.fixture
def generation():
    return {"bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 32002}


@pytest.fixture
def preprocessor():
    return {
        "crop_size": {"height": 224, "width": 224},
        "do_center_crop": True,
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "do_resize": True,
        "image_mean": list(OPENAI_CLIP_MEAN),
        "image_std": list(OPENAI_CLIP_STD),
        "resample": 3,
        "rescale_factor": 1.0 / 255.0,
        "size": {"shortest_edge": 224},
    }


def _minimal_tokenizer_doc(image_id=32000, video_id=32001):
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    idx = 3
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = idx
        idx += 1
    vocab["\u2581"] = idx
    vocab["a"] = idx + 1
    vocab["b"] = idx + 2
    vocab["ab"] = idx + 3
    next_id = idx + 4
    added = [
        {"id": 0, "content": "<unk>", "special": True, "normalized": False, "single_word": False, "lstrip": False, "rstrip": False},
        {"id": 1, "content": "<s>", "special": True, "normalized": False, "single_word": False, "lstrip": False, "rstrip": False},
        {"id": 2, "content": "</s>", "special": True, "normalized": False, "single_word": False, "lstrip": False, "rstrip": False},
        {"id": next_id if image_id is None else image_id, "content": "<image>", "special": True, "normalized": False, "single_word": False, "lstrip": False, "rstrip": False},
        {"id": (next_id + 1) if video_id is None else video_id, "content": "<video>", "special": True, "normalized": False, "single_word": False, "lstrip": False, "rstrip": False},
    ]
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first", "split": False},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}},
        },
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0},
            ],
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": ["a b"],
        },
    }


def test_real_checkpoint_defaults_and_tensor_schema(document, generation, preprocessor):
    config = ModelConfig.parse(document, generation)
    assert config.vision.image_size == 224
    assert config.vision.layer_norm_eps == 1e-5
    assert config.vision.num_patches == 256
    assert config.vision.num_positions == 257
    assert config.vision_encoder_layers == 23
    assert config.text.hidden_size == 4096
    assert config.text.intermediate_size == 11008
    assert config.text.num_hidden_layers == 32
    assert config.text.num_attention_heads == 32
    assert config.text.num_key_value_heads == 32
    assert config.text.rope_theta == 10000.0
    shapes = expected_shapes(config)
    assert len(shapes) == 1077
    assert shapes["image_tower.vision_model.embeddings.position_embedding.weight"] == (257, 1024)
    assert shapes["video_tower.vision_model.embeddings.position_embedding.weight"] == (257, 1024)
    assert shapes["multi_modal_projector.linear_1.weight"] == (4096, 1024)
    assert shapes["language_model.model.embed_tokens.weight"] == (32064, 4096)
    assert shapes["language_model.lm_head.weight"] == (32064, 4096)
    pre = parse_preprocessor(preprocessor, config)
    assert pre.image_size == 224


def test_omitted_fields_match_reference_defaults_separately_from_explicit(generation):
    minimal = {"model_type": "video_llava", "text_config": {"vocab_size": 32064}}
    config = ModelConfig.parse(minimal, generation)
    assert config.vision.hidden_size == 1024
    assert config.vision.patch_size == 14
    assert config.vision.num_hidden_layers == 24
    assert config.text.max_position_embeddings == 2048
    assert config.text.rms_norm_eps == 1e-6


@pytest.mark.parametrize(
    ("section", "name", "value"),
    [
        ("text_config", "num_attention_heads", 32.0),
        ("text_config", "num_key_value_heads", 3),
        ("text_config", "rope_theta", float("inf")),
        ("text_config", "rms_norm_eps", None),
        ("text_config", "attention_bias", True),
        ("text_config", "tie_word_embeddings", True),
        ("vision_config", "hidden_size", 1023),
        ("vision_config", "hidden_act", "gelu"),
        ("vision_config", "num_hidden_layers", 1),
    ],
)
def test_rejects_invalid_or_unsupported_subconfig(document, generation, section, name, value):
    document[section][name] = value
    with pytest.raises(ValueError):
        ModelConfig.parse(document, generation)


def test_rejects_distinct_token_id_collision(document, generation):
    document["video_token_index"] = document["image_token_index"]
    with pytest.raises(ValueError, match="distinct"):
        ModelConfig.parse(document, generation)


def test_rejects_bad_preprocessor_std(document, generation, preprocessor):
    config = ModelConfig.parse(document, generation)
    preprocessor["image_std"] = [0.0, 0.26, 0.27]
    with pytest.raises(ValueError, match="image_std"):
        parse_preprocessor(preprocessor, config)

    # Exact float64 endpoint (1000000.0) exceeds 1e6 in native float32 (1000000.0625).
    preprocessor["image_mean"] = [-18.0, -18.0, -18.0]
    preprocessor["image_std"] = [0.000019, 0.000019, 0.000019]
    with pytest.raises(ValueError, match="non-finite pixels"):
        parse_preprocessor(preprocessor, config)


def test_validates_and_rejects_tokenizer_config(document, generation):
    document["image_token_index"] = 263
    document["video_token_index"] = 264
    config = ModelConfig.parse(document, generation)
    doc = _minimal_tokenizer_doc(image_id=263, video_id=264)
    assert validate_tokenizer(json.dumps(doc).encode("utf-8"), config) == 265

    missing_norm = json.loads(json.dumps(doc))
    del missing_norm["normalizer"]
    with pytest.raises(ValueError, match="normalizer"):
        validate_tokenizer(json.dumps(missing_norm).encode("utf-8"), config)

    bad = json.loads(json.dumps(doc))
    bad["pre_tokenizer"]["prepend_scheme"] = "always"
    with pytest.raises(ValueError, match="Metaspace"):
        validate_tokenizer(json.dumps(bad).encode("utf-8"), config)

    bad2 = json.loads(json.dumps(doc))
    bad2["model"]["merges"] = [["a", "b"]]
    with pytest.raises(ValueError, match="uniform string pairs"):
        validate_tokenizer(json.dumps(bad2).encode("utf-8"), config)

    # Non-UTF-8 (UTF-16) and NUL bytes must be rejected before native bundle embedding.
    with pytest.raises(ValueError, match="NUL|UTF-8"):
        validate_tokenizer(json.dumps(doc).encode("utf-16"), config)

    # Float/bool substitutions must not pass type-sensitive JSON checks.
    bad_float = json.loads(json.dumps(doc))
    bad_float["decoder"]["decoders"][3]["start"] = 1.0
    with pytest.raises(ValueError, match="decoder"):
        validate_tokenizer(json.dumps(bad_float).encode("utf-8"), config)

    bad_bool = json.loads(json.dumps(doc))
    bad_bool["post_processor"]["single"][0]["SpecialToken"]["type_id"] = False
    with pytest.raises(ValueError, match="post_processor"):
        validate_tokenizer(json.dumps(bad_bool).encode("utf-8"), config)

    # Non-standard JSON constants (NaN/Infinity) in ignored fields must be rejected.
    bad_nan = json.dumps(doc).replace('"padding": null', '"padding": null, "extra": NaN')
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        validate_tokenizer(bad_nan.encode("utf-8"), config)

    # Added special token shadowing <image><video> must be rejected.
    bad_shadow = json.loads(json.dumps(doc))
    bad_shadow["added_tokens"].append(
        {
            "id": 265,
            "content": "<image><video>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
    )
    with pytest.raises(ValueError, match="shadow"):
        validate_tokenizer(json.dumps(bad_shadow).encode("utf-8"), config)


def test_build_rejects_max_sequence_length_below_task_media_minimum(
    tmp_path, document, generation, preprocessor
):
    from tensorrt_model_connect import BuildRequest

    from families.video_llava.model import build, min_context_for_task
    from families.video_llava.tokenizer_config import prompt_framing_tokens

    # Build a minimal tokenizer fixture that tokenizes "USER: " and " ASSISTANT:" exactly
    # into 10 non-media rows (1 BOS + 4 prefix + 5 suffix), matching the real checkpoint.
    document["image_token_index"] = 280
    document["video_token_index"] = 281
    config = ModelConfig.parse(document, generation)
    doc = _minimal_tokenizer_doc(image_id=280, video_id=281)
    vocab = doc["model"]["vocab"]
    next_id = len(vocab)
    # Add tokens and merges so "▁USER:▁" -> ["▁US", "ER", ":", "▁"] (4)
    # and "▁ASSISTANT:" -> ["▁A", "SS", "IST", "ANT", ":"] (5).
    for tok in (
        "U",
        "S",
        "E",
        "R",
        ":",
        "A",
        "I",
        "T",
        "N",
        "\u2581U",
        "\u2581US",
        "ER",
        "\u2581A",
        "SS",
        "IS",
        "IST",
        "AN",
        "ANT",
    ):
        if tok not in vocab:
            vocab[tok] = next_id
            next_id += 1
    doc["added_tokens"][3]["id"] = next_id
    doc["added_tokens"][4]["id"] = next_id + 1
    document["image_token_index"] = next_id
    document["video_token_index"] = next_id + 1
    config = ModelConfig.parse(document, generation)
    doc["model"]["merges"] = [
        "\u2581 U",
        "\u2581U S",
        "E R",
        "\u2581 A",
        "S S",
        "I S",
        "IS T",
        "A N",
        "AN T",
    ]
    raw_tokenizer = json.dumps(doc).encode("utf-8")
    framing = prompt_framing_tokens(raw_tokenizer, config)
    assert framing == 10
    assert min_context_for_task(config, "images_text_to_text", framing) == 266
    assert min_context_for_task(config, "video_text_to_text", framing) == 267
    assert min_context_for_task(config, "image_video_text_to_text", framing) == 523

    (tmp_path / "config.json").write_text(json.dumps(document), encoding="utf-8")
    (tmp_path / "generation_config.json").write_text(json.dumps(generation), encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(preprocessor), encoding="utf-8")
    (tmp_path / "tokenizer.json").write_bytes(raw_tokenizer)

    # Reject exact boundary - 1 (including 260 and 265 for images_text_to_text).
    for task, too_small in (
        ("images_text_to_text", 128),
        ("images_text_to_text", 260),
        ("images_text_to_text", 265),
        ("video_text_to_text", 266),
        ("image_video_text_to_text", 522),
    ):
        req = BuildRequest(
            model_dir=tmp_path,
            output_path=tmp_path / "out.bundle",
            family="video_llava",
            task=task,
            precision="bf16",
            max_sequence_length=too_small,
        )
        with pytest.raises(ValueError, match="max_sequence_length"):
            build(req, None)

    # Exact minimum (266 / 267 / 523) passes the context guard and reaches weight loading.
    for task, exact_min in (
        ("images_text_to_text", 266),
        ("video_text_to_text", 267),
        ("image_video_text_to_text", 523),
    ):
        req = BuildRequest(
            model_dir=tmp_path,
            output_path=tmp_path / "out.bundle",
            family="video_llava",
            task=task,
            precision="bf16",
            max_sequence_length=exact_min,
        )
        with pytest.raises(FileNotFoundError):
            build(req, None)


def test_prompt_framing_tokens_matches_hf_tokenizers_across_merge_tables(document, generation):
    tokenizers = pytest.importorskip("tokenizers")
    from families.video_llava.tokenizer_config import prompt_framing_tokens

    # Fixture A: no merges -> every character in "▁USER:▁" (7) and "▁ASSISTANT:" (11) stays unmerged.
    doc_a = _minimal_tokenizer_doc(image_id=263, video_id=264)
    document["image_token_index"] = 263
    document["video_token_index"] = 264
    cfg_a = ModelConfig.parse(document, generation)
    raw_a = json.dumps(doc_a).encode("utf-8")
    framing_a = prompt_framing_tokens(raw_a, cfg_a)
    hf_a = tokenizers.Tokenizer.from_str(raw_a.decode("utf-8"))
    assert framing_a == len(hf_a.encode("USER: <image> ASSISTANT:").ids) - 1
    assert framing_a == len(hf_a.encode("USER: <video> ASSISTANT:").ids) - 1
    assert framing_a == len(hf_a.encode("USER: <image><video> ASSISTANT:").ids) - 2
    assert framing_a > 10

    # Fixture B: merges collapse "USER: " + " ASSISTANT:" to 10 non-media rows.
    doc_b = _minimal_tokenizer_doc(image_id=280, video_id=281)
    vocab = doc_b["model"]["vocab"]
    next_id = len(vocab)
    for tok in (
        "U", "S", "E", "R", ":", "A", "I", "T", "N",
        "\u2581U", "\u2581US", "ER", "\u2581A", "SS", "IS", "IST", "AN", "ANT",
    ):
        if tok not in vocab:
            vocab[tok] = next_id
            next_id += 1
    doc_b["added_tokens"][3]["id"] = next_id
    doc_b["added_tokens"][4]["id"] = next_id + 1
    document["image_token_index"] = next_id
    document["video_token_index"] = next_id + 1
    cfg_b = ModelConfig.parse(document, generation)
    doc_b["model"]["merges"] = [
        "\u2581 U", "\u2581U S", "E R", "\u2581 A", "S S", "I S", "IS T", "A N", "AN T",
    ]
    raw_b = json.dumps(doc_b).encode("utf-8")
    framing_b = prompt_framing_tokens(raw_b, cfg_b)
    hf_b = tokenizers.Tokenizer.from_str(raw_b.decode("utf-8"))
    assert framing_b == 10
    assert framing_b == len(hf_b.encode("USER: <image> ASSISTANT:").ids) - 1
    assert framing_b == len(hf_b.encode("USER: <image><video> ASSISTANT:").ids) - 2
    assert framing_a != framing_b


def test_checkpoint_weights_checks_bf16_headers_and_sharded_index(tmp_path):
    import ml_dtypes
    import numpy as np
    from safetensors.numpy import save_file

    bf16 = np.dtype(ml_dtypes.bfloat16)
    a = np.array([[1.0, -2.0], [0.5, 3.0]], dtype=bf16)
    b = np.array([0.25, -0.5], dtype=bf16)
    save_file({"a": a}, tmp_path / "model-00001-of-00002.safetensors")
    save_file({"b": b}, tmp_path / "model-00002-of-00002.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    with CheckpointWeights(tmp_path, {"a": (2, 2), "b": (2,)}) as weights:
        np.testing.assert_array_equal(weights["a"].astype(np.float32), a.astype(np.float32))
        np.testing.assert_array_equal(weights["b"].astype(np.float32), b.astype(np.float32))

    # Reject wrong dtype before reading tensor.
    save_file({"a": np.zeros((2, 2), dtype=np.float16)}, tmp_path / "model-00001-of-00002.safetensors")
    with pytest.raises(ValueError, match="BF16"):
        with CheckpointWeights(tmp_path, {"a": (2, 2), "b": (2,)}):
            pytest.fail("Accepted F16 tensor for BF16 schema")

    # Reject non-finite BF16 weights with the offending tensor name.
    bad_a = np.array([[1.0, float("nan")], [0.5, 3.0]], dtype=bf16)
    save_file({"a": bad_a}, tmp_path / "model-00001-of-00002.safetensors")
    with CheckpointWeights(tmp_path, {"a": (2, 2), "b": (2,)}) as weights:
        with pytest.raises(ValueError, match="'a' contains non-finite"):
            _ = weights["a"]
