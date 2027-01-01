# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

from families.musicgen_melody.support import describe


def metadata():
    return {
        "model_type": "musicgen_melody",
        "chroma_length": 235,
        "num_chroma": 12,
        "decoder": {
            "model_type": "musicgen_melody_decoder",
            "hidden_size": 1536,
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "ffn_dim": 6144,
            "num_codebooks": 4,
            "vocab_size": 2048,
            "audio_channels": 1,
            "bos_token_id": 2048,
            "pad_token_id": 2048,
            "max_position_embeddings": 2048,
            "activation_function": "gelu",
            "scale_embedding": False,
            "add_cross_attention": False,
        },
        "text_encoder": {
            "model_type": "t5",
            "d_model": 768,
            "num_layers": 12,
            "num_heads": 12,
            "d_kv": 64,
            "d_ff": 3072,
            "vocab_size": 32128,
            "feed_forward_proj": "relu",
        },
        "audio_encoder": {
            "model_type": "encodec",
            "audio_channels": 1,
            "sampling_rate": 32000,
            "hidden_size": 128,
            "codebook_size": 2048,
        },
    }


def test_exact_owner_and_task():
    family, support = resolve_family(ModelMetadata(metadata(), {}))
    assert family == "musicgen_melody"
    assert support.tasks == ("text_to_audio",)
    assert support.default_task == "text_to_audio"
    assert support.default_precision == "fp16"
    assert {(v.precision, v.quantization) for v in support.variants} == {
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    }


def test_omitted_fields_matching_reference_defaults_are_accepted():
    config = metadata()
    for key in ("chroma_length", "num_chroma"):
        del config[key]
    for key in (
        "num_codebooks",
        "vocab_size",
        "audio_channels",
        "bos_token_id",
        "pad_token_id",
        "max_position_embeddings",
        "activation_function",
        "scale_embedding",
        "add_cross_attention",
    ):
        del config["decoder"][key]
    for key in ("d_kv", "vocab_size", "feed_forward_proj"):
        del config["text_encoder"][key]
    for key in ("audio_channels", "hidden_size"):
        del config["audio_encoder"][key]
    support = describe(ModelMetadata(config, {}))
    assert support is not None
    assert support.default_task == "text_to_audio"


@pytest.mark.parametrize(
    "part,key",
    [
        ("decoder", "hidden_size"),
        ("decoder", "num_hidden_layers"),
        ("decoder", "num_attention_heads"),
        ("decoder", "ffn_dim"),
        ("text_encoder", "d_model"),
        ("text_encoder", "num_layers"),
        ("text_encoder", "num_heads"),
        ("text_encoder", "d_ff"),
        ("audio_encoder", "sampling_rate"),
        ("audio_encoder", "codebook_size"),
    ],
)
def test_omitted_fields_whose_reference_defaults_differ_are_rejected(part, key):
    config = copy.deepcopy(metadata())
    del config[part][key]
    assert describe(ModelMetadata(config, {})) is None


@pytest.mark.parametrize(
    "part,key,value",
    [
        (None, "model_type", "musicgen"),
        (None, "chroma_length", 128),
        (None, "num_chroma", 24),
        ("decoder", "model_type", "musicgen_decoder"),
        ("decoder", "hidden_size", 1024),
        ("decoder", "num_hidden_layers", 24),
        ("decoder", "num_attention_heads", 16),
        ("decoder", "ffn_dim", 4096),
        ("decoder", "num_codebooks", 8),
        ("decoder", "audio_channels", 2),
        ("decoder", "audio_channels", True),
        ("decoder", "activation_function", "silu"),
        ("decoder", "scale_embedding", True),
        ("decoder", "add_cross_attention", True),
        ("audio_encoder", "audio_channels", 2),
        ("audio_encoder", "audio_channels", True),
        ("audio_encoder", "sampling_rate", 24000),
        ("audio_encoder", "codebook_size", 1024),
        ("text_encoder", "model_type", "umt5"),
        ("text_encoder", "d_model", 512),
        ("text_encoder", "feed_forward_proj", "gated-gelu"),
        ("text_encoder", "dense_act_fn", "gelu"),
        ("text_encoder", "is_gated_act", True),
    ],
)
def test_other_topologies_are_not_claimed(part, key, value):
    config = copy.deepcopy(metadata())
    if part is None:
        config[key] = value
    else:
        config[part][key] = value
    assert describe(ModelMetadata(config, {})) is None
