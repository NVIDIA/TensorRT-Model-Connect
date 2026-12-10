# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.nystromformer.config import Config, load_config


def checkpoint_config():
    return {
        "architectures": ["NystromformerForMaskedLM"],
        "model_type": "nystromformer",
        "hidden_size": 768,
        "vocab_size": 30000,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "intermediate_size": 3072,
        "max_position_embeddings": 510,
        "num_landmarks": 64,
        "segment_means_seq_len": 64,
        "conv_kernel_size": 65,
        "hidden_act": "gelu_new",
        "layer_norm_eps": 1e-5,
    }


def test_checkpoint_uses_full_attention_and_position_offset():
    config = Config.parse(checkpoint_config(), None)
    assert config.max_length == 510
    assert config.position_table_rows == 512
    assert config.head_size == 64
    assert config.convolution == 65


def test_config_rejects_unsupported_landmark_path():
    metadata = checkpoint_config()
    metadata["segment_means_seq_len"] = 512
    with pytest.raises(ValueError, match="landmark"):
        Config.parse(metadata, None)


@pytest.mark.parametrize("max_length", [0, 511, True, 16.5])
def test_config_rejects_invalid_sequence_bound(max_length):
    with pytest.raises(ValueError, match="max_sequence_length"):
        Config.parse(checkpoint_config(), max_length)


def test_rejects_even_convolution_kernel():
    metadata = checkpoint_config()
    metadata["conv_kernel_size"] = 64
    with pytest.raises(ValueError, match="conv_kernel_size"):
        Config.parse(metadata, None)


@pytest.mark.parametrize(
    "key",
    [
        "segment_means_seq_len",
        "num_landmarks",
        "conv_kernel_size",
        "hidden_act",
        "layer_norm_eps",
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "intermediate_size",
        "max_position_embeddings",
        "vocab_size",
    ],
)
def test_omitted_reference_defaults_are_distinct_from_explicit_null(key):
    metadata = checkpoint_config()
    expected = Config.parse(metadata, None)
    del metadata[key]
    assert Config.parse(metadata, None) == expected
    metadata[key] = None
    with pytest.raises(ValueError, match=key):
        Config.parse(metadata, None)


@pytest.mark.parametrize(
    "epsilon",
    [1e-50, 1e39, 10**1000, float("nan")],
    ids=["underflow", "overflow", "oversized-int", "nan"],
)
def test_epsilon_must_survive_fp32_conversion(epsilon):
    metadata = checkpoint_config()
    metadata["layer_norm_eps"] = epsilon
    with pytest.raises(ValueError, match="layer_norm_eps"):
        Config.parse(metadata, None)


def test_duplicate_configuration_keys_are_rejected(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"layer_norm_eps": 0, "layer_norm_eps": 1e-5}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key: layer_norm_eps"):
        load_config(config)
