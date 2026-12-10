# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Llama 4 config, checkpoint validation, and rotary math."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from families.llama4.config import (
    Llama4Config,
    PreprocessorConfig,
    read_json,
)


def _sample_config_dict() -> dict:
    return {
        "model_type": "llama4",
        "architectures": ["Llama4ForConditionalGeneration"],
        "boi_token_index": 200080,
        "eoi_token_index": 200081,
        "image_token_index": 200092,
        "text_config": {
            "model_type": "llama4_text",
            "vocab_size": 202048,
            "hidden_size": 5120,
            "intermediate_size": 8192,
            "intermediate_size_mlp": 16384,
            "num_hidden_layers": 48,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "hidden_act": "silu",
            "attention_bias": False,
            "max_position_embeddings": 10485760,
            "rms_norm_eps": 1e-5,
            "num_experts_per_tok": 1,
            "num_local_experts": 16,
            "interleave_moe_layer_step": 1,
            "use_qk_norm": True,
            "no_rope_layers": [],
            "attention_chunk_size": 8192,
            "bos_token_id": 200000,
            "eos_token_id": [200001, 200007, 200008],
            "rope_theta": 500000.0,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 16.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 1.0,
                "original_max_position_embeddings": 8192,
            },
        },
        "vision_config": {
            "model_type": "llama4_vision_model",
            "hidden_size": 1408,
            "intermediate_size": 5632,
            "num_hidden_layers": 34,
            "num_attention_heads": 16,
            "num_channels": 3,
            "image_size": 336,
            "patch_size": 14,
            "norm_eps": 1e-5,
            "pixel_shuffle_ratio": 0.5,
            "projector_input_dim": 4096,
            "projector_output_dim": 4096,
            "vision_output_dim": 4096,
            "multi_modal_projector_bias": False,
            "hidden_act": "gelu",
            "vision_feature_select_strategy": "default",
            "vision_feature_layer": -1,
            "rope_theta": 10000,
        },
    }


def test_scout_config_defaults_and_weight_inventory():
    cfg = Llama4Config.from_dict(_sample_config_dict())
    assert cfg.text.num_hidden_layers == 48
    assert cfg.text.no_rope_layers == tuple(int((i + 1) % 4 != 0) for i in range(48))
    assert cfg.text.layer_types[0] == "chunked_attention"
    assert cfg.text.layer_types[3] == "full_attention"
    assert cfg.text.attn_temperature_tuning is True
    assert cfg.text.floor_scale == 8192
    assert cfg.text.attn_scale == pytest.approx(0.1)
    assert cfg.vision.output_tokens_per_tile == 144
    assert len(cfg.stage_ranges()) == 24
    shapes = cfg.weight_shapes()
    assert len(shapes) == 1133
    assert shapes["language_model.model.layers.0.feed_forward.experts.gate_up_proj"] == (
        16,
        5120,
        16384,
    )
    assert shapes["vision_model.positional_embedding_vlm"] == (577, 1408)


def test_config_rejects_duplicate_keys_nonfinite_and_bad_types(tmp_path: Path):
    dup = tmp_path / "dup.json"
    dup.write_text('{"a": 1, "a": 2}', "utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        read_json(dup)

    nan_file = tmp_path / "nan.json"
    nan_file.write_text('{"a": NaN}', "utf-8")
    with pytest.raises(ValueError, match="Non-finite"):
        read_json(nan_file)

    raw = _sample_config_dict()
    raw["text_config"]["num_hidden_layers"] = True
    with pytest.raises(ValueError, match="integer"):
        Llama4Config.from_dict(raw)

    raw2 = _sample_config_dict()
    raw2["text_config"]["num_experts_per_tok"] = 2
    with pytest.raises(ValueError, match="num_experts_per_tok=1"):
        Llama4Config.from_dict(raw2)

    raw3 = _sample_config_dict()
    raw3["vision_config"]["vision_feature_select_strategy"] = "full"
    with pytest.raises(ValueError, match="vision_feature_select_strategy"):
        Llama4Config.from_dict(raw3)

    # Mirror runtime hard limits and BF16 / FP32 edge cases.
    raw_big = _sample_config_dict()
    raw_big["text_config"]["hidden_size"] = 20480
    with pytest.raises(ValueError, match="<= 16384"):
        Llama4Config.from_dict(raw_big)

    with pytest.raises(ValueError, match="BF16"):
        PreprocessorConfig.from_dict(
            {
                "size": {"height": 336, "width": 336},
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [1e-42, 0.5, 0.5],
            },
            expected_image_size=336,
        )

    with pytest.raises(ValueError, match="FP32"):
        PreprocessorConfig.from_dict(
            {
                "size": {"height": 336, "width": 336},
                "rescale_factor": 1e-50,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
            },
            expected_image_size=336,
        )

    raw_ratio = _sample_config_dict()
    raw_ratio["vision_config"]["pixel_shuffle_ratio"] = 0.499999999
    with pytest.raises(ValueError, match="pixel_shuffle_ratio"):
        Llama4Config.from_dict(raw_ratio)

    raw_deep = _sample_config_dict()
    raw_deep["vision_config"]["num_hidden_layers"] = 200
    with pytest.raises(ValueError, match="<= 128"):
        Llama4Config.from_dict(raw_deep)

    raw_veps = _sample_config_dict()
    raw_veps["vision_config"]["norm_eps"] = 1e-6
    with pytest.raises(ValueError, match="norm_eps=1e-5"):
        Llama4Config.from_dict(raw_veps)

    raw_teps = _sample_config_dict()
    raw_teps["text_config"]["rms_norm_eps"] = 1e-100
    with pytest.raises(ValueError, match="FP32 sqrt"):
        Llama4Config.from_dict(raw_teps)

    raw_chunk = _sample_config_dict()
    raw_chunk["text_config"]["attention_chunk_size"] = 1 << 31
    with pytest.raises(ValueError, match="attention_chunk_size"):
        Llama4Config.from_dict(raw_chunk)

    raw_tiny_ratio = _sample_config_dict()
    raw_tiny_ratio["vision_config"]["pixel_shuffle_ratio"] = 1e-310
    with pytest.raises(ValueError, match="pixel_shuffle_ratio"):
        Llama4Config.from_dict(raw_tiny_ratio)

    # Explicit head_dim: null derives hidden_size // num_attention_heads (incl. non-divisible 2576 // 40 = 64).
    raw_null_hd = _sample_config_dict()
    raw_null_hd["text_config"]["hidden_size"] = 2576
    raw_null_hd["text_config"]["head_dim"] = None
    assert Llama4Config.from_dict(raw_null_hd).text.head_dim == 64


def test_omitted_vs_explicit_fields_match_reference_defaults():
    raw = _sample_config_dict()
    del raw["text_config"]["no_rope_layers"]
    del raw["text_config"]["attention_chunk_size"]
    del raw["text_config"]["num_key_value_heads"]
    del raw["text_config"]["head_dim"]
    del raw["vision_config"]["vision_feature_select_strategy"]
    cfg = Llama4Config.from_dict(raw)
    assert cfg.text.attention_chunk_size == 8192
    assert cfg.text.num_key_value_heads == 8
    assert cfg.text.head_dim == 128
    assert cfg.text.no_rope_layers == tuple(int((i + 1) % 4 != 0) for i in range(48))

    pre = PreprocessorConfig.from_dict(
        {
            "size": {"height": 336, "width": 336},
            "max_patches": 16,
            "resize_to_max_canvas": False,
            "resample": 2,
            "rescale_factor": 1.0 / 255.0,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
        },
        expected_image_size=336,
    )
    assert pre.tile_size == 336
    assert pre.max_patches == 16

    with pytest.raises(ValueError, match="BILINEAR"):
        PreprocessorConfig.from_dict(
            {"size": {"height": 336, "width": 336}, "resample": 3},
            expected_image_size=336,
        )


def test_checkpoint_weights_header_validation(tmp_path: Path):
    np = pytest.importorskip("numpy")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    st = pytest.importorskip("safetensors.numpy")

    from families.llama4.checkpoint import CheckpointWeights

    raw = {
        "model_type": "llama4",
        "architectures": ["Llama4ForConditionalGeneration"],
        "boi_token_index": 10,
        "eoi_token_index": 11,
        "image_token_index": 12,
        "text_config": {
            "model_type": "llama4_text",
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 8,
            "intermediate_size_mlp": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "num_experts_per_tok": 1,
            "num_local_experts": 2,
            "bos_token_id": 1,
            "eos_token_id": [2],
        },
        "vision_config": {
            "model_type": "llama4_vision_model",
            "hidden_size": 8,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_channels": 3,
            "image_size": 28,
            "patch_size": 14,
            "pixel_shuffle_ratio": 0.5,
            "projector_input_dim": 16,
            "projector_output_dim": 16,
            "vision_output_dim": 16,
        },
    }
    cfg = Llama4Config.from_dict(raw)
    bf16 = np.dtype(ml_dtypes.bfloat16)
    tensors = {name: np.zeros(shape, dtype=bf16) for name, shape in cfg.weight_shapes().items()}
    st.save_file(tensors, tmp_path / "model.safetensors")

    loaded = CheckpointWeights(tmp_path, cfg)
    assert loaded("language_model.model.norm.weight").shape == (16,)

    # Wrong dtype must be rejected from header before use.
    bad_dir = tmp_path / "bad_dtype"
    bad_dir.mkdir()
    bad_tensors = dict(tensors)
    bad_tensors["language_model.model.norm.weight"] = np.zeros((16,), dtype=np.float32)
    st.save_file(bad_tensors, bad_dir / "model.safetensors")
    with pytest.raises(ValueError, match="expected BF16"):
        CheckpointWeights(bad_dir, cfg)

    # Wrong shape must be rejected.
    bad_shape = tmp_path / "bad_shape"
    bad_shape.mkdir()
    bad_tensors2 = dict(tensors)
    bad_tensors2["language_model.model.norm.weight"] = np.zeros((12,), dtype=bf16)
    st.save_file(bad_tensors2, bad_shape / "model.safetensors")
    with pytest.raises(ValueError, match="shape"):
        CheckpointWeights(bad_shape, cfg)

    # Unsafe shard path in index must be rejected.
    bad_idx = tmp_path / "bad_idx"
    bad_idx.mkdir()
    (bad_idx / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"language_model.model.norm.weight": "../escape.safetensors"}}),
        "utf-8",
    )
    with pytest.raises(ValueError, match="Unsafe"):
        CheckpointWeights(bad_idx, cfg)


def test_rope_and_nope_tables_match_transformers():
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from families.llama4.rope import nope_scale_table, text_rope_tables, vision_rope_tables

    raw = _sample_config_dict()
    cfg = Llama4Config.from_dict(raw)

    hf_cfg = transformers.Llama4Config(**raw)
    hf_text_rope = transformers.models.llama4.modeling_llama4.Llama4TextRotaryEmbedding(
        hf_cfg.text_config
    )
    pos = torch.arange(16, dtype=torch.long).unsqueeze(0)
    freqs_cis = hf_text_rope(torch.zeros((1, 16, 16)), pos)[0]
    cos, sin = text_rope_tables(cfg.text, 16)
    np.testing.assert_allclose(cos, freqs_cis.real.numpy(), atol=1e-6, rtol=0)
    np.testing.assert_allclose(sin, freqs_cis.imag.numpy(), atol=1e-6, rtol=0)

    hf_vis_rope = transformers.models.llama4.modeling_llama4.Llama4VisionRotaryEmbedding(
        hf_cfg.vision_config
    )
    v_cos, v_sin = vision_rope_tables(cfg.vision)
    np.testing.assert_allclose(v_cos, hf_vis_rope.freqs_ci.real.numpy(), atol=1e-6, rtol=0)
    np.testing.assert_allclose(v_sin, hf_vis_rope.freqs_ci.imag.numpy(), atol=1e-6, rtol=0)

    # NoPE temperature tuning across floor_scale=8192 boundary.
    scales = nope_scale_table(cfg.text, 8200).reshape(-1)
    assert scales[0] == pytest.approx(1.0)
    assert scales[8190] == pytest.approx(1.0)
    assert scales[8191] == pytest.approx(1.0 + 0.1 * float(np.log1p(1.0)), abs=1e-6)

    # Tiny positive rope_theta or extreme Llama-3 factor that underflows in FP32 must be rejected.
    bad_theta = _sample_config_dict()
    bad_theta["text_config"]["rope_theta"] = 1e-50
    bad_cfg = Llama4Config.from_dict(bad_theta)
    with pytest.raises(ValueError, match="FP32"):
        text_rope_tables(bad_cfg.text, 16)

    bad_scale = _sample_config_dict()
    bad_scale["text_config"]["rope_theta"] = 1e8
    bad_scale["text_config"]["rope_scaling"]["factor"] = 1e38
    bad_scale_cfg = Llama4Config.from_dict(bad_scale)
    with pytest.raises(ValueError, match="underflowed"):
        text_rope_tables(bad_scale_cfg.text, 16)

    # Distinct factors that round to the same FP32 value must stay finite and match Transformers.
    close_f = _sample_config_dict()
    close_f["text_config"]["rope_scaling"] = {
        "rope_type": "llama3",
        "factor": 8.0,
        "low_freq_factor": 0.15915493667125702,
        "high_freq_factor": 0.159154937,
        "original_max_position_embeddings": 1,
    }
    close_cos, close_sin = text_rope_tables(Llama4Config.from_dict(close_f).text, 8)
    hf_close_rope = transformers.models.llama4.modeling_llama4.Llama4TextRotaryEmbedding(
        transformers.Llama4Config(**close_f).text_config
    )
    close_pos = torch.arange(8, dtype=torch.long).unsqueeze(0)
    close_ref = hf_close_rope(torch.zeros((1, 8, 16)), close_pos)[0]
    assert np.all(np.isfinite(close_cos)) and np.all(np.isfinite(close_sin))
    np.testing.assert_allclose(close_cos, close_ref.real.numpy(), atol=1e-6, rtol=0)
    np.testing.assert_allclose(close_sin, close_ref.imag.numpy(), atol=1e-6, rtol=0)

    # Equal factors hitting the exact cutoff wavelength preserve step behavior (unscaled at cutoff).
    eq_f = _sample_config_dict()
    eq_f["text_config"]["rope_scaling"] = {
        "rope_type": "llama3",
        "factor": 8.0,
        "low_freq_factor": 0.15915493667125702,
        "high_freq_factor": 0.15915493667125702,
        "original_max_position_embeddings": 1,
    }
    eq_cos, eq_sin = text_rope_tables(Llama4Config.from_dict(eq_f).text, 8)
    assert np.all(np.isfinite(eq_cos)) and np.all(np.isfinite(eq_sin))
    assert eq_cos[1, 0] == pytest.approx(float(np.cos(np.float32(1.0))), abs=1e-6)
    assert eq_sin[1, 0] == pytest.approx(float(np.sin(np.float32(1.0))), abs=1e-6)

    # Overflowing derived FP32 wavelengths/cutoffs must be rejected rather than skipping scaling.
    ovf = _sample_config_dict()
    ovf["text_config"]["rope_theta"] = 1e38
    ovf["text_config"]["rope_scaling"] = {
        "rope_type": "llama3",
        "factor": 8.0,
        "low_freq_factor": 1e-39,
        "high_freq_factor": 1e-39,
        "original_max_position_embeddings": 1,
    }
    with pytest.raises(ValueError, match="FP32|overflowed"):
        text_rope_tables(Llama4Config.from_dict(ovf).text, 8)


def test_processor_and_tokenizer_template_rejections(tmp_path: Path, monkeypatch):
    from families.llama4.model import O200K_SPLIT_PATTERN, _validate_processor, _validate_tokenizer

    cfg = Llama4Config.from_dict(_sample_config_dict())
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "size": {"height": 336, "width": 336},
                "max_patches": 16,
                "resample": 2,
                "rescale_factor": 1.0 / 255.0,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
            }
        ),
        "utf-8",
    )
    (tmp_path / "processor_config.json").write_text(
        json.dumps({"patch_size": 14.0, "image_token": "<|image|>"}), "utf-8"
    )
    with pytest.raises(ValueError, match="patch_size"):
        _validate_processor(tmp_path, cfg)

    (tmp_path / "processor_config.json").write_text(
        json.dumps({"patch_size": 14, "pixel_shuffle_ratio": 0.25, "image_token": "<|image|>"}),
        "utf-8",
    )
    with pytest.raises(ValueError, match="pixel_shuffle_ratio"):
        _validate_processor(tmp_path, cfg)

    tok_mod = pytest.importorskip("tokenizers")
    vocab = {sym: i for i, sym in enumerate(tok_mod.pre_tokenizers.ByteLevel.alphabet())}
    tiny = _sample_config_dict()
    tiny["boi_token_index"] = 260
    tiny["eoi_token_index"] = 261
    tiny["image_token_index"] = 262
    tiny["text_config"]["vocab_size"] = 300
    tiny["text_config"]["bos_token_id"] = 256
    tiny["text_config"]["eos_token_id"] = [257]
    tiny_cfg = Llama4Config.from_dict(tiny)
    specials = [
        "<|begin_of_text|>",
        "<|eot|>",
        "<|header_start|>",
        "<|header_end|>",
        "<|image_start|>",
        "<|image_end|>",
        "<|patch|>",
        "<|image|>",
        "<|tile_x_separator|>",
        "<|tile_y_separator|>",
    ]
    added = [
        {
            "id": 256 + i,
            "content": s,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for i, s in enumerate(specials)
    ]
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "normalizer": None,
        "added_tokens": added,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": O200K_SPLIT_PATTERN},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": {
            "type": "Sequence",
            "processors": [
                {
                    "type": "ByteLevel",
                    "add_prefix_space": True,
                    "trim_offsets": False,
                    "use_regex": True,
                },
                {
                    "type": "TemplateProcessing",
                    "single": [
                        {"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
                        {"Sequence": {"id": "A", "type_id": 0}},
                    ],
                    "pair": [
                        {"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
                        {"Sequence": {"id": "A", "type_id": 0}},
                        {"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 1}},
                        {"Sequence": {"id": "B", "type_id": 1}},
                    ],
                    "special_tokens": {
                        "<|begin_of_text|>": {
                            "id": "<|begin_of_text|>",
                            "ids": [256],
                            "tokens": ["<|begin_of_text|>"],
                        },
                        "<|eot|>": {
                            "id": "<|eot|>",
                            "ids": [257],
                            "tokens": ["<|eot|>"],
                        },
                    },
                },
            ],
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": [],
        },
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tok_json), "utf-8")
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 256, "eos_token_id": [257]}), "utf-8"
    )
    with pytest.raises(ValueError, match="BOS"):
        _validate_tokenizer(tmp_path, tiny_cfg)

    # Reject non-empty sequence_bias in generation_config.json.
    del tok_json["post_processor"]["processors"][1]["special_tokens"]["<|eot|>"]
    (tmp_path / "tokenizer.json").write_text(json.dumps(tok_json), "utf-8")
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 256, "eos_token_id": [257], "sequence_bias": {"257": 1.0}}),
        "utf-8",
    )
    with pytest.raises(ValueError, match="sequence_bias"):
        _validate_tokenizer(tmp_path, tiny_cfg)

    (tmp_path / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 256, "eos_token_id": [257], "num_beams": 2}),
        "utf-8",
    )
    with pytest.raises(ValueError, match="num_beams"):
        _validate_tokenizer(tmp_path, tiny_cfg)

    (tmp_path / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 256, "eos_token_id": [257], "stop_strings": ["END"]}),
        "utf-8",
    )
    with pytest.raises(ValueError, match="stop_strings"):
        _validate_tokenizer(tmp_path, tiny_cfg)

    (tmp_path / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 256, "eos_token_id": [257], "max_time": 1.0}),
        "utf-8",
    )
    with pytest.raises(ValueError, match="max_time"):
        _validate_tokenizer(tmp_path, tiny_cfg)

    # Explicit null defaults and sampling-only warpers are accepted for greedy builds.
    (tmp_path / "generation_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": 256,
                "eos_token_id": [257],
                "num_beams": None,
                "repetition_penalty": None,
                "typical_p": 0.9,
                "epsilon_cutoff": 1e-4,
                "eta_cutoff": 1e-4,
            }
        ),
        "utf-8",
    )
    _validate_tokenizer(tmp_path, tiny_cfg)

    # Reject shard symlink escaping the checkpoint directory or pointing directly to unrelated shared blobs.
    from families.llama4.checkpoint import CheckpointWeights
    from families.llama4.config import read_checkpoint_bytes

    np = pytest.importorskip("numpy")
    outside = tmp_path / "outside_escape.safetensors"
    outside.write_bytes(b"not-a-shard")
    escape_dir = tmp_path / "escape_ckpt"
    escape_dir.mkdir()
    (escape_dir / "model.safetensors").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        CheckpointWeights(escape_dir, tiny_cfg)

    fake_hub = tmp_path / "hub"
    (fake_hub / "blobs").mkdir(parents=True)
    # Works even with cache env vars unset for local snapshots in custom Hub caches.
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    secret = fake_hub / "blobs" / "unrelated.txt"
    secret.write_text("unrelated", "utf-8")
    snap_dir = fake_hub / "models--org--repo" / "snapshots" / "rev1"
    snap_dir.mkdir(parents=True)
    (fake_hub / "models--org--repo" / "refs").mkdir(parents=True, exist_ok=True)
    repo_blobs = fake_hub / "models--org--repo" / "blobs"
    repo_blobs.mkdir(parents=True, exist_ok=True)
    valid_d = "cd" + "1" * 62
    (repo_blobs / valid_d).write_text("ok", "utf-8")
    (snap_dir / "valid.txt").symlink_to(f"../../blobs/{valid_d}")
    assert read_checkpoint_bytes(snap_dir, "valid.txt", max_bytes=64) == b"ok"

    # Positive 2-hop shared HF hub blob chain: snapshots/rev1 -> repo blobs -> hub blobs/<2hex>/<digest2>.
    shared_d1 = "ef" + "2" * 62
    shared_d2 = "34" + "5" * 62
    (fake_hub / "blobs" / "34").mkdir(parents=True, exist_ok=True)
    (fake_hub / "blobs" / "34" / shared_d2).write_text("shared-ok", "utf-8")
    (repo_blobs / shared_d1).symlink_to(f"../../blobs/34/{shared_d2}")
    (snap_dir / "shared.txt").symlink_to(f"../../blobs/{shared_d1}")
    assert read_checkpoint_bytes(snap_dir, "shared.txt", max_bytes=64) == b"shared-ok"

    (snap_dir / "LICENSE").symlink_to("../../../blobs/unrelated.txt")
    with pytest.raises(ValueError, match="escapes"):
        read_checkpoint_bytes(snap_dir, "LICENSE", max_bytes=64)

    # Reject symlinked 2-char prefix bucket directory inside hub blobs.
    outside_dir = tmp_path / "outside_bucket"
    outside_dir.mkdir(exist_ok=True)
    d64 = "ab" + "0" * 62
    (outside_dir / d64).write_text("escaped", "utf-8")
    (fake_hub / "blobs" / "ab").symlink_to(outside_dir)
    (repo_blobs / d64).symlink_to(f"../../blobs/ab/{d64}")
    (snap_dir / "NOTICE").symlink_to(f"../../blobs/{d64}")
    with pytest.raises(ValueError, match="escapes"):
        read_checkpoint_bytes(snap_dir, "NOTICE", max_bytes=64)

    # Standalone NumPy fallback path works without pre-importing ml_dtypes.
    import subprocess
    import sys

    probe_dir = tmp_path / "np_bf16"
    probe_dir.mkdir()
    bf16_np = pytest.importorskip("ml_dtypes").bfloat16
    from safetensors.numpy import save_file

    small_raw = _sample_config_dict()
    small_raw["vision_config"].update(
        {
            "hidden_size": 16,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 28,
            "patch_size": 14,
            "projector_input_dim": 16,
            "projector_output_dim": 16,
            "vision_output_dim": 16,
        }
    )
    small_raw["text_config"].update(
        {
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 16,
            "intermediate_size_mlp": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_local_experts": 2,
            "moe_layers": [0],
            "no_rope_layers": [1],
            "bos_token_id": 0,
            "eos_token_id": [1],
        }
    )
    small_raw.update({"boi_token_index": 2, "eoi_token_index": 3, "image_token_index": 4})
    small_cfg = Llama4Config.from_dict(small_raw)
    tensors = {k: np.zeros(sh, dtype=bf16_np) for k, sh in small_cfg.weight_shapes().items()}
    tensors["language_model.model.embed_tokens.weight"][0, 0] = bf16_np(-1.5)
    tensors["language_model.model.embed_tokens.weight"][0, 1] = bf16_np(3.25)
    tensors["language_model.model.embed_tokens.weight"][0, 2] = bf16_np(0.125)
    save_file(tensors, probe_dir / "model.safetensors")
    (probe_dir / "config.json").write_text(json.dumps(small_raw), "utf-8")
    probe_script = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "from pathlib import Path\n"
        "from families.llama4.config import Llama4Config, read_json\n"
        "from families.llama4.checkpoint import CheckpointWeights\n"
        "p = Path(sys.argv[1])\n"
        "w = CheckpointWeights(p, Llama4Config.from_dict(read_json(p / 'config.json')))\n"
        "arr = w('language_model.model.embed_tokens.weight')\n"
        "if arr.dtype.name != 'uint16' or arr.shape != (32, 16) or "
        "tuple(int(x) for x in arr[0, :3]) != (0xBFC0, 0x4050, 0x3E00):\n"
        "    raise SystemExit('BF16 bit pattern mismatch')\n"
    )
    subprocess.run([sys.executable, "-c", probe_script, str(probe_dir)], check=True)


def test_conftest_accepts_sibling_e2e_id_and_rejects_unknown_typo():
    from types import SimpleNamespace

    from families.llama4.tests.conftest import _E2E_FILE, pytest_collection_modifyitems

    llama4_item = SimpleNamespace(
        path=_E2E_FILE,
        originalname="test_e2e",
        callspec=SimpleNamespace(id="case_name0"),
    )
    sibling_e2e_item = SimpleNamespace(
        path=Path("families/clef/tests/test_e2e.py"),
        originalname="test_e2e",
        callspec=SimpleNamespace(id="clef-invoice"),
        iter_markers=lambda _name=None: [],
    )
    sibling_empty_placeholder = SimpleNamespace(
        path=Path("families/clef/tests/test_e2e.py"),
        originalname="test_e2e",
        callspec=SimpleNamespace(id="case0"),
        iter_markers=lambda _name=None: [
            SimpleNamespace(kwargs={"reason": "got empty parameter set ['case']"})
        ],
    )
    host_param_item = SimpleNamespace(
        path=Path("families/timm_res2net/tests/test_model.py"),
        originalname="test_e2e_setup",
        callspec=SimpleNamespace(id="backend"),
    )

    def _cfg(testcase: str) -> SimpleNamespace:
        return SimpleNamespace(
            getoption=lambda name: [testcase] if name == "--e2e-testcase" else []
        )

    # Valid sibling test_e2e.py ID is accepted during mixed collection.
    pytest_collection_modifyitems(_cfg("clef-invoice"), [llama4_item, sibling_e2e_item])
    # Empty-parametrization placeholder IDs (e.g. pytest 7.3 case_name0 / case0) are rejected.
    with pytest.raises(pytest.UsageError, match="case_name0"):
        pytest_collection_modifyitems(_cfg("case_name0"), [llama4_item])
    with pytest.raises(pytest.UsageError, match="case0"):
        pytest_collection_modifyitems(_cfg("case0"), [llama4_item, sibling_empty_placeholder])
    # Unknown typo is rejected even when a sibling E2E item is collected.
    with pytest.raises(pytest.UsageError, match="clef-typo"):
        pytest_collection_modifyitems(_cfg("clef-typo"), [llama4_item, sibling_e2e_item])
    # Host-test parameter IDs from non-test_e2e.py files are rejected.
    with pytest.raises(pytest.UsageError, match="backend"):
        pytest_collection_modifyitems(_cfg("backend"), [llama4_item, host_param_item])
    # Known llama4 manifest testcase passes before -k/-m deselection.
    pytest_collection_modifyitems(_cfg("llama-4-scout-17b-16e-instruct-bf16-ocr"), [llama4_item])
