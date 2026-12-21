# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration parsing, validation, and sample-limit tests for LASR CTC."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from families.lasr import config as cfg_mod


def _write_minimal_dir(root: Path, *, config_overrides=None, encoder_overrides=None,
                       fe_overrides=None, pre_overrides=None, tok_cfg_overrides=None) -> Path:
    encoder = {
        "model_type": "lasr_encoder",
        "hidden_size": 512,
        "intermediate_size": 2048,
        "num_hidden_layers": 17,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "hidden_act": "silu",
        "attention_bias": False,
        "convolution_bias": False,
        "conv_kernel_size": 32,
        "subsampling_conv_channels": 256,
        "subsampling_conv_kernel_size": 5,
        "subsampling_conv_stride": 2,
        "num_mel_bins": 128,
        "max_position_embeddings": 10000,
        "layer_norm_eps": 1e-6,
        "batch_norm_momentum": 0.01,
        "feed_forward_residual_weights": [1.5, 0.5],
        "conv_residual_weights": [2.0, 1.0],
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    }
    if encoder_overrides:
        encoder.update(encoder_overrides)
    top = {
        "model_type": "lasr_ctc",
        "vocab_size": 512,
        "pad_token_id": 0,
        "encoder_config": encoder,
    }
    if config_overrides:
        top.update(config_overrides)
    fe = {
        "feature_extractor_type": "LasrFeatureExtractor",
        "feature_size": 128,
        "sampling_rate": 16000,
        "n_fft": 512,
        "win_length": 400,
        "hop_length": 160,
        "padding_value": 0.0,
    }
    if fe_overrides:
        fe.update(fe_overrides)
    tok_cfg = {
        "tokenizer_class": "LasrTokenizer",
        "pad_token": "<epsilon>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
    }
    if tok_cfg_overrides:
        tok_cfg.update(tok_cfg_overrides)

    (root / "config.json").write_text(json.dumps(top), encoding="utf-8")
    (root / "processor_config.json").write_text(
        json.dumps({"processor_class": "LasrProcessor", "feature_extractor": fe}), encoding="utf-8")
    if pre_overrides is not None:
        pre = dict(fe)
        pre.update(pre_overrides)
        (root / "preprocessor_config.json").write_text(json.dumps(pre), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")
    return root


_PIECES = {"<epsilon>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}


def test_resolve_medasr_defaults(tmp_path: Path):
    root = _write_minimal_dir(tmp_path, pre_overrides={"feature_extractor_type": "LASRFeatureExtractor"})
    cfg = cfg_mod.resolve(root, _PIECES)
    assert cfg.vocab_size == 512
    assert cfg.blank_id == 0
    assert cfg.encoder.hidden_size == 512
    assert cfg.encoder.head_dim == 64
    assert cfg.encoder.conv_kernel_size == 32
    assert cfg.encoder.feed_forward_residual_weights == (1.5, 0.5)
    assert cfg.encoder.conv_residual_weights == (2.0, 1.0)
    limits = cfg_mod.sample_limits(cfg)
    assert limits["min_samples"] == 2320
    assert cfg.output_frames(2319) == 0
    assert cfg.output_frames(2320) == 1
    assert cfg.output_frames(700800) == 1092
    assert limits["max_samples"] == 960000
    assert limits["max_output_frames"] == cfg.output_frames(960000)


def test_duplicate_json_keys_rejected(tmp_path: Path):
    p = tmp_path / "dup.json"
    p.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="repeats the key"):
        cfg_mod.read_json(p)


@pytest.mark.parametrize("overrides,exc,match", [
    ({"model_type": "wav2vec2"}, NotImplementedError, "model_type"),
    ({"architectures": ["Wav2Vec2ForCTC"]}, NotImplementedError, "architectures"),
    ({"vocab_size": True}, ValueError, "JSON integer"),
    ({"vocab_size": 512.0}, ValueError, "JSON integer"),
    ({"pad_token_id": None}, NotImplementedError, "pad_token_id null"),
    ({"pad_token_id": 512}, NotImplementedError, "outside vocab_size"),
])
def test_bad_top_config_rejected(tmp_path: Path, overrides, exc, match):
    root = _write_minimal_dir(tmp_path, config_overrides=overrides)
    with pytest.raises(exc, match=match):
        cfg_mod.resolve(root, _PIECES)


@pytest.mark.parametrize("overrides,exc,match", [
    ({"hidden_act": "gelu"}, NotImplementedError, "hidden_act"),
    ({"num_attention_heads": 7, "num_key_value_heads": 7}, NotImplementedError, "not divisible"),
    ({"num_attention_heads": 8, "num_key_value_heads": 4}, NotImplementedError, "differs from num_attention_heads"),
    ({"head_dim": 63}, NotImplementedError, "even for RoPE"),
    ({"head_dim": None}, ValueError, "must not be null"),
    ({"head_dim": 2147483646}, ValueError, "up to"),
    ({"rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0}}, NotImplementedError, "rope_type"),
    ({"rope_theta": 500000.0}, NotImplementedError, "rope_theta"),
    ({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, NotImplementedError, "rope_scaling"),
    ({"rope_parameters": {"rope_type": "default", "rope_theta": 0.0}}, ValueError, "positive"),
    ({"rope_parameters": {"rope_type": "default", "rope_theta": 1e-40}}, ValueError, "positive float32|non-finite"),
    ({"layer_norm_eps": 0.0}, ValueError, "positive"),
    ({"layer_norm_eps": 1e-50}, ValueError, "positive in float32"),
    ({"feed_forward_residual_weights": [1.5]}, ValueError, "two-element list"),
    ({"conv_residual_weights": [True, 1.0]}, ValueError, "JSON number"),
    ({"dropout": 1.5}, ValueError, "outside"),
    ({"attention_bias": 1}, ValueError, "JSON boolean"),
])
def test_bad_encoder_config_rejected(tmp_path: Path, overrides, exc, match):
    root = _write_minimal_dir(tmp_path, encoder_overrides=overrides)
    with pytest.raises(exc, match=match):
        cfg_mod.resolve(root, _PIECES)


def test_disagreeing_preprocessor_and_processor_rejected(tmp_path: Path):
    root = _write_minimal_dir(tmp_path, pre_overrides={"hop_length": 320})
    with pytest.raises(ValueError, match="disagree"):
        cfg_mod.resolve(root, _PIECES)


def test_non_16khz_sampling_rate_rejected(tmp_path: Path):
    d1 = tmp_path / "proc_22k"
    d1.mkdir()
    _write_minimal_dir(d1, fe_overrides={"sampling_rate": 22050})
    with pytest.raises(NotImplementedError, match="16000 Hz"):
        cfg_mod.resolve(d1, _PIECES)

    d2 = tmp_path / "pre_only_22k"
    d2.mkdir()
    _write_minimal_dir(d2, pre_overrides={"sampling_rate": 22050})
    (d2 / "processor_config.json").unlink()
    with pytest.raises(NotImplementedError, match="16000 Hz"):
        cfg_mod.resolve(d2, _PIECES)


def test_omitted_vs_null_tokenizer_pad_token(tmp_path: Path):
    # Omitted pad_token uses LasrTokenizer's default "<pad>".
    d_default = tmp_path / "omitted"
    d_default.mkdir()
    _write_minimal_dir(d_default)
    (d_default / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "LasrTokenizer"}), encoding="utf-8")
    cfg = cfg_mod.resolve(d_default, {"<pad>": 0})
    assert cfg.blank_id == 0

    # Explicit null pad_token must still be rejected.
    d_null = tmp_path / "explicit_null"
    d_null.mkdir()
    _write_minimal_dir(d_null, tok_cfg_overrides={"pad_token": None})
    with pytest.raises(ValueError, match="pad_token must not be null"):
        cfg_mod.resolve(d_null, {"<pad>": 0})

    # extra_special_tokens dict overriding pad_token takes precedence over top-level pad_token.
    d_override_ok = tmp_path / "pad_override_ok"
    d_override_ok.mkdir()
    _write_minimal_dir(
        d_override_ok,
        tok_cfg_overrides={"pad_token": "<pad>", "extra_special_tokens": {"pad_token": "<epsilon>"}},
    )
    assert cfg_mod.resolve(d_override_ok, {"<epsilon>": 0, "<pad>": 1}).blank_id == 0

    d_override_mismatch = tmp_path / "pad_override_mismatch"
    d_override_mismatch.mkdir()
    _write_minimal_dir(
        d_override_mismatch,
        tok_cfg_overrides={"pad_token": "<epsilon>", "extra_special_tokens": {"pad_token": "<pad>"}},
    )
    with pytest.raises(NotImplementedError, match="differs from config pad_token_id"):
        cfg_mod.resolve(d_override_mismatch, {"<epsilon>": 0, "<pad>": 1})

    # Numeric top-level pad_token must still be rejected even when shadowed by extra_special_tokens dict.
    d_bad_shadowed_pad = tmp_path / "bad_shadowed_pad"
    d_bad_shadowed_pad.mkdir()
    _write_minimal_dir(
        d_bad_shadowed_pad,
        tok_cfg_overrides={"pad_token": 123, "extra_special_tokens": {"pad_token": "<epsilon>"}},
    )
    with pytest.raises(ValueError, match="pad_token must be a token"):
        cfg_mod.resolve(d_bad_shadowed_pad, {"<epsilon>": 0})

    # Explicit null num_key_value_heads must be rejected (matching Transformers 5.2.0), while omission defaults to heads.
    d_kv_null = tmp_path / "kv_heads_null"
    d_kv_null.mkdir()
    _write_minimal_dir(d_kv_null, encoder_overrides={"num_key_value_heads": None})
    with pytest.raises(ValueError, match="num_key_value_heads must not be null"):
        cfg_mod.resolve(d_kv_null, _PIECES)

    # Oversized static weight tensor (subsampler.conv_1 [8192, 4096, 64] = 2**31 > int32_max) must be rejected.
    d_big_weight = tmp_path / "oversized_static_weight"
    d_big_weight.mkdir()
    _write_minimal_dir(
        d_big_weight,
        encoder_overrides={
            "hidden_size": 4096,
            "intermediate_size": 8192,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "subsampling_conv_channels": 8192,
            "subsampling_conv_kernel_size": 64,
        },
    )
    with pytest.raises(ValueError, match="static tensor subsampler.conv_1.weight"):
        cfg_mod.resolve(d_big_weight, _PIECES)


def test_sample_limits_rejects_bad_max_sequence_length(tmp_path: Path):
    cfg = cfg_mod.resolve(_write_minimal_dir(tmp_path), _PIECES)
    with pytest.raises(ValueError, match="integer sample count"):
        cfg_mod.sample_limits(cfg, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer sample count"):
        cfg_mod.sample_limits(cfg, 16000.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="longest clip"):
        cfg_mod.sample_limits(cfg, 2319)
    # Respects max_position_embeddings cap when smaller than 600 s.
    small_dir = tmp_path / "small"
    small_dir.mkdir()
    small_cfg = cfg_mod.resolve(_write_minimal_dir(small_dir, encoder_overrides={"max_position_embeddings": 10}),
                                _PIECES)
    limits = cfg_mod.sample_limits(small_cfg)
    assert small_cfg.output_frames(limits["max_samples"]) == 10
    assert small_cfg.output_frames(limits["max_samples"] + 1) == 11
    with pytest.raises(ValueError, match="longest clip"):
        cfg_mod.sample_limits(small_cfg, limits["max_samples"] + 1)
    # Enforces quadratic attention-score volume cap even when max_position_embeddings is large.
    wide_dir = tmp_path / "wide_heads"
    wide_dir.mkdir()
    wide_cfg = cfg_mod.resolve(
        _write_minimal_dir(
            wide_dir,
            encoder_overrides={
                "hidden_size": 512,
                "num_attention_heads": 16,
                "num_key_value_heads": 16,
                "max_position_embeddings": 20000,
            },
        ),
        _PIECES,
    )
    wide_limits = cfg_mod.sample_limits(wide_cfg)
    assert wide_cfg.encoder.num_heads * wide_limits["max_output_frames"] ** 2 <= cfg_mod.MAX_ATTENTION_SCORES
    with pytest.raises(ValueError, match="longest clip"):
        cfg_mod.sample_limits(wide_cfg, 600 * 16000)
    # Enforces subsampler dense_0 [mel_frames, hidden_size] int32 volume cap down to the first rejected sample count.
    dense_dir = tmp_path / "dense_mel_cap"
    dense_dir.mkdir()
    dense_cfg = cfg_mod.resolve(
        _write_minimal_dir(
            dense_dir,
            encoder_overrides={
                "hidden_size": 4096,
                "intermediate_size": 8192,
                "num_attention_heads": 8,
                "num_key_value_heads": 8,
                "subsampling_conv_stride": 16,
                "max_position_embeddings": 20000,
            },
            fe_overrides={"hop_length": 1},
        ),
        _PIECES,
    )
    dense_limits = cfg_mod.sample_limits(dense_cfg)
    int32_max = (1 << 31) - 1
    fe = dense_cfg.front_end
    mel_at_max = (dense_limits["max_samples"] - fe.win_length) // fe.hop_length + 1
    mel_past_max = (dense_limits["max_samples"] + 1 - fe.win_length) // fe.hop_length + 1
    assert mel_at_max * dense_cfg.encoder.hidden_size <= int32_max
    assert mel_past_max * dense_cfg.encoder.hidden_size > int32_max
    with pytest.raises(ValueError, match="longest clip"):
        cfg_mod.sample_limits(dense_cfg, dense_limits["max_samples"] + 1)
    # Accounts for +8 bias-folded columns in rank-2 linear inputs (intermediate_size + 8).
    fold_dir = tmp_path / "fold_width_cap"
    fold_dir.mkdir()
    fold_cfg = cfg_mod.resolve(
        _write_minimal_dir(
            fold_dir,
            encoder_overrides={
                "hidden_size": 64,
                "intermediate_size": 262143,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "attention_bias": True,
                "max_position_embeddings": 20000,
            },
        ),
        _PIECES,
    )
    max_folded_frames = int32_max // (262143 + 8)
    assert (max_folded_frames + 1) * 262143 <= int32_max
    assert (max_folded_frames + 1) * (262143 + 8) > int32_max
    fold_max = cfg_mod._max_samples_for_frames(fold_cfg, max_folded_frames)
    fold_limits = cfg_mod.sample_limits(fold_cfg, fold_max)
    assert fold_limits["max_output_frames"] == max_folded_frames
    with pytest.raises(ValueError, match="longest clip"):
        cfg_mod.sample_limits(fold_cfg, fold_max + 1)
