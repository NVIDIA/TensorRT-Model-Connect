# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest

from families.qwen4_moe_fp8.config import DecoderConfig
from families.qwen4_moe_fp8.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


@pytest.fixture
def raw_config():
    return {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "language_model_only": False,
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "hc_count": 4,
            "hc_lowrank": 256,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2048,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 512,
            "split_ngram_parts": 128,
            "ple_conv_kernel_size": 4,
            "max_position_embeddings": 1048576,
            "attention_bias": False,
            "hidden_act": "silu",
            "output_gate_type": "sigmoid",
            "rms_norm_eps": 1e-6,
            "eos_token_id": 248044,
            "rope_parameters": {
                "rope_type": "default",
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
            },
        },
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_per_tensor": False,
            "act_per_tensor": False,
            "weight_block_size": [128, 128],
            "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
        },
    }


@pytest.fixture(autouse=True)
def complete_layer_schedule(raw_config):
    raw_config["text_config"]["layer_types"] *= 10


def test_checkpoint_identity_and_quantization_scope(raw_config):
    support = describe(ModelMetadata(raw_config, {}))
    assert support.default_precision == "bf16"
    assert [(v.precision, v.quantization) for v in support.variants] == [("bf16", "fp8")]

    bf16 = deepcopy(raw_config)
    del bf16["quantization_config"]
    assert describe(ModelMetadata(bf16, {})) is None

    wrong_architecture = deepcopy(raw_config)
    wrong_architecture["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    assert describe(ModelMetadata(wrong_architecture, {})) is None


def test_default_discovery_selects_fp8_checkpoint(raw_config):
    family, support = resolve_family(ModelMetadata(raw_config, {}))
    assert family == "qwen4_moe_fp8"
    assert support.variants[0].quantization == "fp8"


@pytest.mark.parametrize(
    "field,value",
    [
        ("hidden_size", 2048.0),
        ("layer_types", ["full_attention"] * 40),
        ("indexer_budget", 4096),
        ("norm_topk_prob", None),
        ("attention_bias", 0),
        ("rms_norm_eps", 0),
        ("rms_norm_eps", float("inf")),
        ("eos_token_id", 248320),
    ],
)
def test_config_rejects_unsupported_or_invalid_text_values(raw_config, field, value):
    raw_config["text_config"][field] = value
    with pytest.raises(ValueError, match=field):
        DecoderConfig.from_hf(raw_config)


def test_reference_defaults_and_layer_state_schedule(raw_config):
    config = DecoderConfig.from_hf(raw_config)
    assert config.norm_topk_prob is True
    assert config.layer_types[:5] == (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
    )
    assert config.eos_token_id == 248044
    assert config.rms_norm_eps == 1e-6
