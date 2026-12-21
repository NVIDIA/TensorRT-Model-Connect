# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VaultGemma-specific decoder and weight contracts."""

import math

import pytest


@pytest.fixture
def checkpoint_config():
    return {
        "architectures": ["VaultGemmaForCausalLM"],
        "model_type": "vaultgemma",
        "hidden_activation": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "intermediate_size": 6912,
        "head_dim": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_hidden_layers": 26,
        "vocab_size": 256000,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "query_pre_attn_scalar": 256,
        "layer_types": ["full_attention"] * 26,
        "sliding_window": 512,
        "attn_logit_softcapping": None,
        "final_logit_softcapping": None,
        "bos_token_id": 2,
        "eos_token_id": 1,
    }


def test_weight_contract_matches_tied_bias_free_checkpoint(checkpoint_config):
    from families.vaultgemma.config import read_config, tensor_shapes

    config = read_config(checkpoint_config, None)
    shapes = tensor_shapes(config)
    assert config.capacity == 1024
    assert shapes["model.embed_tokens.weight"] == (256000, 1152)
    assert shapes["model.layers.0.self_attn.q_proj.weight"] == (1024, 1152)
    assert shapes["model.layers.0.self_attn.o_proj.weight"] == (1152, 1024)
    assert shapes["model.layers.25.pre_feedforward_layernorm.weight"] == (1152,)
    assert sum(math.prod(shape) for shape in shapes.values()) == 1_038_741_120
    assert "lm_head.weight" not in shapes


@pytest.mark.parametrize(
    "change",
    [
        {"layer_types": ["sliding_attention"] * 26},
        {"layer_types": ["full_attention"] * 25},
        {"attn_logit_softcapping": 50.0},
        {"final_logit_softcapping": 30.0},
        {"attention_bias": True},
        {"tie_word_embeddings": False},
        {"num_key_value_heads": 3},
        {"head_dim": 255},
        {"query_pre_attn_scalar": 0},
        {"rope_scaling": {"rope_type": "linear", "factor": 2}},
    ],
)
def test_rejects_configuration_with_different_decoder_semantics(checkpoint_config, change):
    from families.vaultgemma.config import read_config

    with pytest.raises(ValueError):
        read_config({**checkpoint_config, **change}, None)


@pytest.mark.parametrize("limit", [True, 1, 1025])
def test_rejects_invalid_context_profile(checkpoint_config, limit):
    from families.vaultgemma.config import read_config

    with pytest.raises(ValueError):
        read_config(checkpoint_config, limit)


@pytest.mark.parametrize(
    "change",
    [
        {"precision": "fp16"},
        {"backend": "trt_rtx"},
        {"task": "text_to_token_features"},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"quantization": "fp8"},
        {"fp32_layers": (0,)},
        {"image_height": 16},
    ],
)
def test_rejects_unsupported_build_requests_before_loading_weights(tmp_path, change):
    from tensorrt_model_connect import BuildRequest

    from families.vaultgemma.model import build

    fields = {
        "model_dir": tmp_path,
        "output_path": tmp_path / "test.bundle",
        "family": "vaultgemma",
        "task": "text_continuation",
        "precision": "bf16",
    }
    with pytest.raises(ValueError):
        build(BuildRequest(**(fields | change)), None)


def test_runtime_sized_cache_is_explicitly_unsupported(tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.vaultgemma.model import build

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "test.bundle",
        family="vaultgemma",
        task="text_continuation",
        precision="bf16",
        dynamic_kv_cache=True,
    )
    with pytest.raises(NotImplementedError, match="does not support dynamic_kv_cache"):
        build(request, None)


@pytest.mark.parametrize("field", ["attn_logit_softcapping", "final_logit_softcapping"])
def test_missing_softcap_fields_do_not_mean_null(checkpoint_config, field):
    from families.vaultgemma.config import read_config

    del checkpoint_config[field]
    with pytest.raises(ValueError, match="requires explicit null"):
        read_config(checkpoint_config, None)
