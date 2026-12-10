# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.prophetnet.config import Config, relative_bucket

CHECKPOINT_CONFIG = {
    "model_type": "prophetnet",
    "architectures": ["ProphetNetForConditionalGeneration"],
    "max_position_embeddings": 512,
    "vocab_size": 30522,
    "hidden_size": 1024,
    "encoder_ffn_dim": 4096,
    "decoder_ffn_dim": 4096,
    "num_encoder_layers": 12,
    "num_decoder_layers": 12,
    "num_encoder_attention_heads": 16,
    "num_decoder_attention_heads": 16,
    "num_buckets": 32,
    "relative_max_distance": 128,
    "ngram": 2,
    "activation_function": "gelu",
    "is_encoder_decoder": True,
    "decoder_start_token_id": 102,
    "eos_token_id": 102,
    "pad_token_id": 0,
}


def test_prediction_position_requires_an_extra_embedding_row():
    cfg = Config.parse(CHECKPOINT_CONFIG, None)
    assert cfg.capacity == 510
    assert cfg.decoder_start == cfg.eos == 102
    assert Config.parse(CHECKPOINT_CONFIG, 64).capacity == 64
    with pytest.raises(ValueError, match="max_sequence_length"):
        Config.parse(CHECKPOINT_CONFIG, 511)


def test_relative_buckets_clip_and_preserve_small_distances():
    assert [relative_bucket(d, 32, 128) for d in (-8, 0, 1, 15, 16, 32, 64, 128, 999)] == [
        0,
        0,
        1,
        15,
        16,
        21,
        26,
        31,
        31,
    ]


def test_reference_defaults_are_used_for_omitted_fields():
    cfg = Config.parse(
        {"model_type": "prophetnet", "architectures": ["ProphetNetForConditionalGeneration"]}, 128
    )
    assert (cfg.width, cfg.vocab, cfg.decoder_layers, cfg.decoder_heads) == (1024, 30522, 12, 16)
    assert (cfg.pad, cfg.eos, cfg.decoder_start) == (0, 2, 0)
    assert (cfg.ngram, cfg.buckets, cfg.max_distance) == (2, 32, 128)


def test_bucket_uses_reference_float32_rounding():
    assert relative_bucket(8, 9, 128) == 5
