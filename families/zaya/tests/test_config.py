# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate Zaya configuration parsing, defaults, and rejection paths."""

import pytest

from ..config import HYBRID, HYBRID_SLIDING, parse_config, read_object


def _base_config():
    return {
        "architectures": ["ZayaForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 2,
        "cca_time0": 2,
        "cca_time1": 2,
        "dtype": "bfloat16",
        "eos_token_id": 106,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "lm_head_bias": False,
        "max_position_embeddings": 131072,
        "model_type": "zaya",
        "moe_intermediate_size": 2048,
        "num_attention_heads": 8,
        "num_experts": 16,
        "num_experts_per_tok": 1,
        "num_hidden_layers": 40,
        "num_key_value_heads": 2,
        "pad_token_id": 0,
        "partial_rotary_factor": 0.5,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {
            "hybrid": {
                "partial_rotary_factor": 0.5,
                "rope_theta": 5000000,
                "rope_type": "default",
            },
            "hybrid_sliding": {
                "partial_rotary_factor": 0.5,
                "rope_theta": 10000.0,
                "rope_type": "default",
            },
            "rope_type": "default",
        },
        "router_hidden_size": 256,
        "sliding_window": None,
        "tie_word_embeddings": True,
        "use_cache": True,
        "vocab_size": 262272,
        "layer_types": ["hybrid"] * 40,
    }


def test_parse_published_zaya1_8b_config():
    cfg = parse_config(_base_config())
    assert cfg.num_hidden_layers == 40
    assert cfg.attention_width == 1024
    assert cfg.kv_width == 256
    assert cfg.conv_channels == 1280
    assert cfg.conv_kernel_size == 2
    assert cfg.num_key_value_groups == 4
    assert cfg.rope_by_layer_type[HYBRID].rope_theta == 5_000_000.0
    assert cfg.rope_by_layer_type[HYBRID].rotary_dim == 64


def test_omitted_optional_fields_match_zaya_reference_defaults():
    minimal = {"model_type": "zaya", "architectures": ["ZayaForCausalLM"]}
    cfg = parse_config(minimal)
    assert cfg.vocab_size == 262272
    assert cfg.hidden_size == 2048
    assert cfg.num_hidden_layers == 40
    assert cfg.num_attention_heads == 8
    assert cfg.num_key_value_heads == 2
    assert cfg.head_dim == 128
    assert cfg.num_experts == 16
    assert cfg.num_experts_per_tok == 1
    assert cfg.router_hidden_size == 256
    assert cfg.cca_time0 == 2
    assert cfg.cca_time1 == 2
    assert cfg.layer_types == (HYBRID,) * 40
    assert cfg.rope_by_layer_type[HYBRID].rotary_dim == 64


def test_hybrid_sliding_requires_valid_sliding_window():
    raw = _base_config()
    raw["num_hidden_layers"] = 2
    raw["layer_types"] = [HYBRID, HYBRID_SLIDING]
    raw["sliding_window"] = None
    with pytest.raises(ValueError, match="sliding_window"):
        parse_config(raw)

    raw["sliding_window"] = 64
    cfg = parse_config(raw)
    assert cfg.sliding_window == 64
    assert cfg.rope_by_layer_type[HYBRID_SLIDING].rope_theta == 10_000.0


@pytest.mark.parametrize(
    ("mutator", "pattern"),
    [
        (lambda c: c.update(dtype="float16"), "dtype"),
        (lambda c: c.update(hidden_act="gelu"), "hidden_act"),
        (lambda c: c.update(attention_bias=True), "attention_bias"),
        (lambda c: c.update(lm_head_bias=True), "lm_head_bias"),
        (lambda c: c.update(tie_word_embeddings=False), "tie_word_embeddings"),
        (lambda c: c.update(num_experts_per_tok=2), "num_experts_per_tok"),
        (lambda c: c.update(num_hidden_layers=True), "num_hidden_layers"),
        (lambda c: c.update(rms_norm_eps=float("nan")), "rms_norm_eps"),
        (lambda c: c.update(rms_norm_eps=0.0), "rms_norm_eps"),
        (lambda c: c.update(num_attention_heads=7, num_key_value_heads=2), "divisible"),
        (lambda c: c.update(head_dim=63), "even"),
        (lambda c: c.update(quantization_config={"quant_method": "fp8"}), "quantization_config"),
        (lambda c: c.update(eos_token_id=262272), "eos_token_id"),
        (lambda c: c.update(bos_token_id=-1), "bos_token_id"),
        (
            lambda c: c["rope_parameters"]["hybrid"].update(rope_type="yarn"),
            "rope_type",
        ),
        (
            lambda c: c["rope_parameters"].update(unknown_key=1),
            "unsupported rope_parameters",
        ),
        (
            lambda c: c["rope_parameters"]["hybrid"].update(partial_rotary_factor=0.0),
            "partial_rotary_factor",
        ),
        (lambda c: c.update(layer_types=None), "layer_types"),
        (lambda c: c.update(rope_parameters=None), "rope_parameters"),
        (lambda c: c.update(dtype=None), "dtype"),
        (lambda c: c.update(partial_rotary_factor=None), "partial_rotary_factor"),
        (lambda c: c.update(partial_rotary_factor=1.0), "conflicts"),
        (
            lambda c: c.update(hidden_size=65536, router_hidden_size=65536),
            "tensor volume limit",
        ),
    ],
)
def test_invalid_configs_are_rejected(mutator, pattern):
    raw = _base_config()
    mutator(raw)
    with pytest.raises(ValueError, match=pattern):
        parse_config(raw)


def test_read_object_rejects_duplicate_keys(tmp_path):
    bad = tmp_path / "dup.json"
    bad.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        read_object(bad)


def test_build_rejects_non_boolean_tokenizer_config_flags(tmp_path):
    import json
    from types import SimpleNamespace

    from ..model import build

    (tmp_path / "config.json").write_text(json.dumps(_base_config()), encoding="utf-8")
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 2, "eos_token_id": 106}), encoding="utf-8"
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"add_bos_token": "true", "add_eos_token": False}), encoding="utf-8"
    )
    req = SimpleNamespace(
        family="zaya",
        task="text_continuation",
        backend="trt",
        precision="bf16",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        dynamic_kv_cache=False,
        quantization=None,
        fp32_layers=(),
        graph_transform=None,
        mtp_seq_len=None,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        model_dir=tmp_path,
        max_sequence_length=128,
        verbose=False,
    )
    with pytest.raises(ValueError, match="boolean add_bos_token=True"):
        build(req, None)

    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"add_bos_token": True, "add_eos_token": False}), encoding="utf-8"
    )
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 2.0, "eos_token_id": 106}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="model BOS token"):
        build(req, None)
