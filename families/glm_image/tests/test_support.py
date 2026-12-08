# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free checkpoint identity, task policy, and contract tests for GLM-Image."""

from __future__ import annotations

import pytest

from families.glm_image.config import (
    EXPECTED_SPLIT_PATTERN,
    SchedulerConfig,
    compute_t2i_schedule,
    extract_glyph_texts,
    parse_ar_text_config,
    parse_byt5_config,
    parse_dit_config,
    parse_scheduler_config,
    parse_vae_config,
    resolve_geometry,
    validate_ar_tokenizer_json,
    validate_model_index,
)
from families.glm_image.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_pipeline_class_selects_text_to_image() -> None:
    support = describe(ModelMetadata(config={}, model_index={"_class_name": "GlmImagePipeline"}))
    assert support is not None
    assert support.tasks == ("text_to_image",)
    assert support.default_task == "text_to_image"
    assert support.default_precision == "bf16"


def test_checkpoint_resolves_to_exactly_this_family() -> None:
    family, support = resolve_family(
        ModelMetadata(config={}, model_index={"_class_name": "GlmImagePipeline"})
    )
    assert family == "glm_image"
    assert support.default_task == "text_to_image"


def test_unrelated_glm_and_image_pipelines_are_not_claimed() -> None:
    for meta in (
        ModelMetadata(config={"model_type": "glm_ocr"}, model_index={}),
        ModelMetadata(config={"model_type": "glm"}, model_index={}),
        ModelMetadata(config={"model_type": "glm_image"}, model_index={}),
        ModelMetadata(config={}, model_index={"_class_name": "QwenImage21Pipeline"}),
        ModelMetadata(config={}, model_index={}),
    ):
        assert describe(meta) is None


def test_model_index_validation_rejects_unexpected_components() -> None:
    valid = {
        "_class_name": "GlmImagePipeline",
        "vision_language_encoder": ["transformers", "GlmImageForConditionalGeneration"],
        "text_encoder": ["transformers", "T5EncoderModel"],
        "tokenizer": ["transformers", "ByT5Tokenizer"],
        "processor": ["transformers", "GlmImageProcessor"],
        "transformer": ["diffusers", "GlmImageTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    }
    validate_model_index(valid)
    bad = dict(valid)
    bad["scheduler"] = ["diffusers", "DDIMScheduler"]
    with pytest.raises(ValueError, match="model_index.scheduler"):
        validate_model_index(bad)


def test_strict_config_rejects_non_integer_and_inconsistent_values() -> None:
    base_ar = {
        "model_type": "glm_image",
        "architectures": ["GlmImageForConditionalGeneration"],
        "image_start_token_id": 16384,
        "image_end_token_id": 16385,
        "text_config": {
            "model_type": "glm_image_text",
            "hidden_act": "silu",
            "hidden_size": 4096,
            "intermediate_size": 13696,
            "num_hidden_layers": 40,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-5,
            "vocab_size": 168064,
            "vision_vocab_size": 16512,
            "eos_token_id": 16385,
            "pad_token_id": 167841,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000,
                "partial_rotary_factor": 0.5,
                "mrope_section": [8, 12, 12],
            },
        },
    }
    cfg = parse_ar_text_config(base_ar)
    assert cfg.rotary_dim == 64

    # Float 1.0 must not be coerced to int.
    bad = {**base_ar, "text_config": {**base_ar["text_config"], "num_hidden_layers": 40.0}}
    with pytest.raises(ValueError, match="integer"):
        parse_ar_text_config(bad)

    # Boolean must not be coerced to int.
    bad_bool = {**base_ar, "text_config": {**base_ar["text_config"], "num_key_value_heads": True}}
    with pytest.raises(ValueError, match="integer"):
        parse_ar_text_config(bad_bool)

    # Non-finite float rejected.
    bad_nan = {**base_ar, "text_config": {**base_ar["text_config"], "rms_norm_eps": float("nan")}}
    with pytest.raises(ValueError, match="finite"):
        parse_ar_text_config(bad_nan)

    # Subnormal positive epsilons that underflow to 0 in float32 rejected.
    bad_eps = {**base_ar, "text_config": {**base_ar["text_config"], "rms_norm_eps": 1e-50}}
    with pytest.raises(ValueError, match="float32"):
        parse_ar_text_config(bad_eps)

    # Subnormal rope_theta that narrows to 0 in float32 rejected.
    bad_theta = {
        **base_ar,
        "text_config": {
            **base_ar["text_config"],
            "rope_parameters": {**base_ar["text_config"]["rope_parameters"], "rope_theta": 1e-50},
        },
    }
    with pytest.raises(ValueError, match="float32"):
        parse_ar_text_config(bad_theta)


def test_generation_config_uses_transformers_defaults_and_byt5_rejects_custom_tokens(
    tmp_path,
) -> None:
    import json

    from families.glm_image.config import parse_ar_generation_config, validate_byt5_tokenizer_dir

    ar_cfg = parse_ar_text_config(
        {
            "model_type": "glm_image",
            "image_start_token_id": 16384,
            "image_end_token_id": 16385,
            "text_config": {
                "model_type": "glm_image_text",
                "hidden_act": "silu",
                "hidden_size": 4096,
                "intermediate_size": 13696,
                "num_hidden_layers": 40,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "max_position_embeddings": 131072,
                "rms_norm_eps": 1e-5,
                "vocab_size": 168064,
                "vision_vocab_size": 16512,
                "eos_token_id": 16385,
                "pad_token_id": 167841,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000,
                    "partial_rotary_factor": 0.5,
                    "mrope_section": [8, 12, 12],
                },
            },
        }
    )
    gen_path = tmp_path / "generation_config.json"
    gen_path.write_text("{}", encoding="utf-8")
    defaults = parse_ar_generation_config(gen_path, ar_cfg)
    assert defaults.do_sample is True
    assert defaults.temperature == 1.0
    assert defaults.top_p == 1.0
    assert defaults.top_k == 50

    # Even when generation_config.json sets do_sample=false, bundle keeps Diffusers pipeline default True.
    gen_path.write_text(json.dumps({"do_sample": False}), encoding="utf-8")
    assert parse_ar_generation_config(gen_path, ar_cfg).do_sample is True

    # Lone UTF-16 surrogates in JSON keys or values must be rejected before bundle build.
    from families.glm_image.config import parse_json_object_bytes

    with pytest.raises(ValueError, match="surrogate"):
        parse_json_object_bytes(b'{"a": "\\uD800"}', "surrogate_test")
    assert parse_json_object_bytes(b'{"ok": "\\uD83D\\uDE00"}', "valid_pair") == {
        "ok": "\U0001f600"
    }

    for bad_gen in (
        {"repetition_penalty": 2.0},
        {"min_new_tokens": 5},
        {"forced_eos_token_id": 1},
        {"sequence_bias": {"1": 2.0}},
    ):
        gen_path.write_text(json.dumps(bad_gen), encoding="utf-8")
        with pytest.raises(ValueError, match="unsupported generation_config"):
            parse_ar_generation_config(gen_path, ar_cfg)

    byt5_cfg = parse_byt5_config(
        {
            "model_type": "t5",
            "feed_forward_proj": "gated-gelu",
            "dense_act_fn": "gelu_new",
            "vocab_size": 384,
            "d_model": 1472,
            "d_kv": 64,
            "d_ff": 3584,
            "num_layers": 12,
            "num_heads": 6,
            "relative_attention_num_buckets": 32,
            "relative_attention_max_distance": 128,
            "layer_norm_epsilon": 1e-6,
            "pad_token_id": 0,
            "eos_token_id": 1,
        }
    )
    tok_dir = tmp_path / "byt5_tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "ByT5Tokenizer"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="added_tokens_decoder"):
        validate_byt5_tokenizer_dir(tok_dir, byt5_cfg)

    full_decoder = {
        "0": {"content": "<pad>", "lstrip": False, "rstrip": False, "single_word": False},
        "1": {"content": "</s>", "lstrip": False, "rstrip": False, "single_word": False},
        "2": {"content": "<unk>", "lstrip": False, "rstrip": False, "single_word": False},
        **{
            str(259 + i): {
                "content": f"<extra_id_{i}>",
                "lstrip": False,
                "rstrip": False,
                "single_word": False,
            }
            for i in range(byt5_cfg.vocab_size - 259)
        },
    }
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "ByT5Tokenizer", "added_tokens_decoder": full_decoder}),
        encoding="utf-8",
    )
    (tok_dir / "added_tokens.json").write_text(json.dumps({"<custom>": 259}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported ByT5 added token"):
        validate_byt5_tokenizer_dir(tok_dir, byt5_cfg)


def test_geometry_glyph_and_schedule_contracts() -> None:
    geom = resolve_geometry(
        512,
        512,
        512,
        vae_scale=8,
        patch_size=2,
        max_image_seq_len=4096,
        ar_max_pos=131072,
    )
    assert (geom.token_h, geom.token_w) == (16, 16)
    assert (geom.prev_token_h, geom.prev_token_w) == (16, 16)
    assert geom.ar_max_new_tokens == 513
    assert geom.image_seq_len == 1024

    with pytest.raises(ValueError, match="divisible by 32"):
        resolve_geometry(
            500, 512, 512, vae_scale=8, patch_size=2, max_image_seq_len=4096, ar_max_pos=131072
        )
    with pytest.raises(ValueError, match="image_width"):
        resolve_geometry(
            64, 16384, 512, vae_scale=8, patch_size=2, max_image_seq_len=4096, ar_max_pos=131072
        )
    with pytest.raises(ValueError, match="max_sequence_length"):
        resolve_geometry(
            512, 512, 32769, vae_scale=8, patch_size=2, max_image_seq_len=4096, ar_max_pos=131072
        )

    assert extract_glyph_texts("no quotes here") == [""]
    assert extract_glyph_texts("Show 'ABC' and \"DEF\"") == ["ABC", "DEF"]

    sched_cfg = SchedulerConfig(
        num_train_timesteps=1000,
        base_image_seq_len=256,
        max_image_seq_len=4096,
        base_shift=0.25,
        max_shift=0.75,
        shift=1.0,
        use_dynamic_shifting=True,
        time_shift_type="linear",
    )
    ts, sigmas = compute_t2i_schedule(20, 1024, sched_cfg)
    assert len(ts) == 20 and len(sigmas) == 21
    assert ts[0] == 1000.0 and sigmas[0] == 1.0 and sigmas[-1] == 0.0
    with pytest.raises(ValueError, match="strictly decreasing"):
        compute_t2i_schedule(1000, 1024, sched_cfg)


def test_component_config_parsers_reject_unsupported_variants() -> None:
    with pytest.raises(ValueError, match="gated-gelu"):
        parse_byt5_config(
            {"model_type": "t5", "feed_forward_proj": "relu", "dense_act_fn": "gelu_new"}
        )
    with pytest.raises(ValueError, match="divisible by 4"):
        parse_dit_config({"_class_name": "GlmImageTransformer2DModel", "attention_head_dim": 62})
    with pytest.raises(ValueError, match="use_post_quant_conv"):
        parse_vae_config({"_class_name": "AutoencoderKL", "use_post_quant_conv": True})
    with pytest.raises(ValueError, match="float32"):
        parse_vae_config(
            {
                "_class_name": "AutoencoderKL",
                "use_post_quant_conv": False,
                "in_channels": 3,
                "out_channels": 3,
                "latent_channels": 16,
                "block_out_channels": [128, 256, 512, 512],
                "up_block_types": ["UpDecoderBlock2D"] * 4,
                "layers_per_block": 2,
                "norm_num_groups": 32,
                "act_fn": "silu",
                "mid_block_add_attention": False,
                "latents_mean": [0.0] * 16,
                "latents_std": [1e-50] + [1.0] * 15,
            }
        )
    with pytest.raises(ValueError, match="linear"):
        parse_scheduler_config(
            {
                "_class_name": "FlowMatchEulerDiscreteScheduler",
                "time_shift_type": "exponential",
                "use_dynamic_shifting": True,
            }
        )


def test_tokenizer_contract_rejects_bad_version_and_missing_bytes() -> None:
    base = {
        "version": "1.0",
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": EXPECTED_SPLIT_PATTERN},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
            ],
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
            "vocab": {"a": 0},
            "merges": [],
        },
        "added_tokens": [],
    }
    with pytest.raises(ValueError, match="ByteLevel byte tokens"):
        validate_ar_tokenizer_json(base, 10)
    bad_ver = {**base, "version": "2.0"}
    with pytest.raises(ValueError, match="version"):
        validate_ar_tokenizer_json(bad_ver, 10)
    bad_pp = {**base, "post_processor": {"type": "TemplateProcessing"}}
    with pytest.raises(ValueError, match="post_processor"):
        validate_ar_tokenizer_json(bad_pp, 10)


def test_unicode_tables_generator_produces_valid_header(tmp_path) -> None:
    import re
    from pathlib import Path

    from families.glm_image.tools.generate_unicode_tables import generate

    generated = tmp_path / "unicode_tables.h"
    generate(generated)
    gen_text = generated.read_text(encoding="utf-8")
    checked_in = (Path(__file__).resolve().parents[1] / "runtime" / "unicode_tables.h").read_text(
        encoding="utf-8"
    )
    for table in ("kLetters", "kNumbers", "kSpaces"):
        assert f"constexpr Range {table}[]" in gen_text
        assert f"constexpr Range {table}[]" in checked_in
    # Parse each table independently and verify strictly increasing, non-overlapping ranges.
    pair_re = re.compile(r"\{0x([0-9A-Fa-f]+)u,\s*0x([0-9A-Fa-f]+)u\}")
    for text in (gen_text, checked_in):
        total = 0
        for table in ("kLetters", "kNumbers", "kSpaces"):
            m = re.search(rf"constexpr Range {table}\[\]\s*=\s*\{{(.*?)\}};", text, flags=re.S)
            assert m is not None, f"missing table {table}"
            pairs = [(int(a, 16), int(b, 16)) for a, b in pair_re.findall(m.group(1))]
            assert len(pairs) >= 5
            prev_hi = -1
            for lo, hi in pairs:
                assert lo <= hi
                assert prev_hi < lo, f"{table} out of order or overlapping: {prev_hi:#x} >= {lo:#x}"
                prev_hi = hi
            total += len(pairs)
        assert total > 500
