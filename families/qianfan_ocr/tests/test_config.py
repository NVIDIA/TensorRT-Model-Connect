# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from io import BytesIO
from types import SimpleNamespace

import pytest

from families.qianfan_ocr import model as builder
from families.qianfan_ocr.checkpoint import _SPLIT, load_config, parse_config, validate_tokenizer, weight_shapes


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
    ("vision_config", "num_hidden_layers", 1_000_000),
    ("vision_config", "use_qk_norm", True),
    ("vision_config", "attention_bias", False),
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


@pytest.mark.parametrize(("key", "value"), [
    ("vision_feature_layer", -2),
    ("vision_feature_select_strategy", "full"),
])
def test_rejects_unsupported_vision_feature_selection(key, value):
    model, *rest = _metadata()
    model[key] = value
    with pytest.raises(ValueError, match=key):
        parse_config(model, *rest)


def test_duplicate_stop_token_is_rejected():
    model, image, processor, generation = _metadata()
    generation["eos_token_id"] = [7, 7]
    with pytest.raises(ValueError, match="duplicate eos_token_id"):
        parse_config(model, image, processor, generation)


def test_rotary_position_angles_must_fit_fp32():
    model, *rest = _metadata()
    model["text_config"].update(head_dim=128, rope_theta=1.2e-38)
    with pytest.raises(ValueError, match="rope_theta position angles"):
        parse_config(model, *rest)


@pytest.mark.parametrize(("key", "value"), [("image_mean", 1e38), ("image_std", 1e-50)])
def test_image_normalization_matches_float32_range(key, value):
    model, image, processor, generation = _metadata()
    image[key][0] = value
    with pytest.raises(ValueError, match=key):
        parse_config(model, image, processor, generation)


@pytest.mark.parametrize(("mean", "std"), [(1e30, 1.2e-38), (3.99999989, 1.17549441e-38)])
def test_image_range_accounts_for_normalization_division(mean, std):
    model, image, processor, generation = _metadata()
    image["image_mean"][0], image["image_std"][0] = mean, std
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


def _tokenizer_checkpoint(directory, merges):
    from tokenizers.pre_tokenizers import ByteLevel

    vocab = {text: i for i, text in enumerate(sorted(ByteLevel.alphabet()))}
    vocab["ab"] = len(vocab)
    specials = {
        text: len(vocab) + i
        for i, text in enumerate(("<img>", "<IMG_CONTEXT>", "</img>", "<|im_start|>", "<|im_end|>"))
    }
    bytelevel = {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False, "trim_offsets": True}
    data = {
        "version": "1.0", "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": _SPLIT}, "behavior": "Isolated", "invert": False},
            bytelevel,
        ]},
        "decoder": bytelevel, "post_processor": bytelevel,
        "added_tokens": [
            dict(id=token, content=text, special=True, single_word=False, lstrip=False,
                 rstrip=False, normalized=False)
            for text, token in specials.items()
        ],
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
    }
    file = directory / "tokenizer.json"
    file.write_text(json.dumps(data))
    model, image, processor, generation = _metadata()
    model["image_token_id"] = specials["<IMG_CONTEXT>"]
    model["eos_token_id"] = specials["<|im_end|>"]
    model["text_config"].update(vocab_size=512, head_dim=128)
    return file, parse_config(model, image, processor, generation)


@pytest.mark.parametrize("pair", ["a b", ["a", "b"]])
def test_duplicate_bpe_merge_is_rejected(tmp_path, pair):
    file, config = _tokenizer_checkpoint(tmp_path, [pair, pair])
    with pytest.raises(ValueError, match="duplicate BPE merge"):
        validate_tokenizer(file, config)


@pytest.fixture
def mock_build(tmp_path, monkeypatch):
    file, config = _tokenizer_checkpoint(tmp_path, [["a", "b"]])
    monkeypatch.setattr(builder, "load_config", lambda _: config)
    decoder = SimpleNamespace(build_decoder_engines=lambda *args, **kwargs: (b"prefill", b"decode"))
    vision = SimpleNamespace(build_vision_engine=lambda *args, **kwargs: b"vision")
    monkeypatch.setitem(sys.modules, "families.qianfan_ocr.decoder_engine", decoder)
    monkeypatch.setitem(sys.modules, "families.qianfan_ocr.vision_engine", vision)
    request = SimpleNamespace(
        task="images_text_to_text", backend="trt", precision="bf16", max_batch_size=1,
        tensor_parallel_size=1, context_parallel_size=1, quantization=None, fp32_layers=[],
        dynamic_kv_cache=False, image_height=None, image_width=None, video_num_frames=None,
        mtp_seq_len=None, max_prefill_tokens=None, model_dir=tmp_path, max_sequence_length=4096, verbose=False,
    )
    return file, config, request, vision


def test_context_budget_includes_chat_framing(mock_build):
    _, config, request, _ = mock_build
    request.max_sequence_length = config.vision.image_tokens + 2
    with pytest.raises(ValueError, match="smallest image prompt"):
        builder.build(request, None)


def test_smallest_image_prompt_accepts_an_explicit_empty_system_turn(mock_build, monkeypatch):
    file, config, request, _ = mock_build
    _, tokenizer = validate_tokenizer(file, config)
    prompt = ("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<img>"
              "<IMG_CONTEXT><IMG_CONTEXT><IMG_CONTEXT><IMG_CONTEXT>"
              "</img>\n<|im_end|>\n<|im_start|>assistant\n")
    request.max_sequence_length = len(tokenizer.encode(prompt, add_special_tokens=False).ids)

    def reach_checkpoint(*args):
        raise RuntimeError("reached checkpoint")

    monkeypatch.setattr(builder.Checkpoint, "open", reach_checkpoint)
    with pytest.raises(RuntimeError, match="reached checkpoint"):
        builder.build(request, None)


@pytest.mark.parametrize(("precision", "head_dim"), [("bf16", 64), ("fp32", 32)])
def test_unaligned_cache_is_rejected_before_build(mock_build, monkeypatch, precision, head_dim):
    from dataclasses import replace

    _, config, request, _ = mock_build
    request.precision = precision
    monkeypatch.setattr(builder, "load_config", lambda _: replace(config, text=replace(config.text, head_dim=head_dim)))
    with pytest.raises(ValueError, match="256-byte aligned"):
        builder.build(request, None)


def test_build_writes_validated_tokenizer_after_checkpoint_replacement(mock_build, monkeypatch):
    import torch

    file, _, request, vision = mock_build
    original = file.read_bytes()
    monkeypatch.setattr(builder.Checkpoint, "open", lambda *args: None)
    monkeypatch.setattr(builder.Checkpoint, "validate", lambda *args: None)
    monkeypatch.setattr(builder.Checkpoint, "raw", lambda *args: torch.zeros(1, dtype=torch.bfloat16))

    def replace_tokenizer(*args, **kwargs):
        file.write_bytes(b"replacement")
        return b"vision"

    vision.build_vision_engine = replace_tokenizer
    sections = {}
    writer = SimpleNamespace(set_header=lambda **kwargs: None, add_json=lambda *args: None,
                             add_bytes=sections.__setitem__, open_section=lambda _: BytesIO())
    builder.build(request, writer)
    assert file.read_bytes() == b"replacement"
    assert sections["tokenizer.json"] == original
