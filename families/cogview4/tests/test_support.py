# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free checkpoint identity, task policy, and contract tests for CogView4."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from families.cogview4.config import (
    EXPECTED_SPLIT_PATTERN,
    compute_t2i_schedule,
    parse_dit_config,
    parse_json_object_bytes,
    parse_scheduler_config,
    parse_text_encoder_config,
    parse_vae_config,
    resolve_geometry,
    validate_model_index,
    validate_tokenizer_dir,
    validate_tokenizer_json,
)
from families.cogview4.model import build
from families.cogview4.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def _byte_vocab_dict() -> dict[str, int]:
    vocab: dict[str, int] = {}
    extra = 0
    for byte in range(256):
        is_printable = (33 <= byte <= 126) or (161 <= byte <= 172) or (174 <= byte <= 255)
        ch = chr(byte) if is_printable else chr(256 + extra)
        if not is_printable:
            extra += 1
        vocab[ch] = byte
    return vocab


def _valid_tokenizer_json() -> dict:
    return {
        "version": "1.0",
        "normalizer": None,
        "truncation": None,
        "padding": None,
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
        "post_processor": {
            "type": "Sequence",
            "processors": [
                {"type": "ByteLevel", "add_prefix_space": True, "use_regex": True},
                {
                    "type": "TemplateProcessing",
                    "single": [
                        {"SpecialToken": {"id": "[gMASK]", "type_id": 0}},
                        {"SpecialToken": {"id": "<sop>", "type_id": 0}},
                        {"Sequence": {"id": "A", "type_id": 0}},
                    ],
                    "special_tokens": {
                        "[gMASK]": {"id": "[gMASK]", "ids": [257], "tokens": ["[gMASK]"]},
                        "<sop>": {"id": "<sop>", "ids": [258], "tokens": ["<sop>"]},
                    },
                },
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
            "vocab": _byte_vocab_dict(),
            "merges": [],
        },
        "added_tokens": [
            {
                "id": 256,
                "content": "<|endoftext|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 257,
                "content": "[gMASK]",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 258,
                "content": "<sop>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
    }


def test_pipeline_class_selects_text_to_image() -> None:
    support = describe(ModelMetadata(config={}, model_index={"_class_name": "CogView4Pipeline"}))
    assert support is not None
    assert support.tasks == ("text_to_image",)
    assert support.default_task == "text_to_image"
    assert support.default_precision == "bf16"


def test_checkpoint_resolves_to_exactly_this_family() -> None:
    family, support = resolve_family(
        ModelMetadata(config={}, model_index={"_class_name": "CogView4Pipeline"})
    )
    assert family == "cogview4"
    assert support.default_task == "text_to_image"


def test_unrelated_pipelines_and_models_are_not_claimed() -> None:
    for meta in (
        ModelMetadata(config={"model_type": "glm"}, model_index={}),
        ModelMetadata(config={"model_type": "glm4"}, model_index={}),
        ModelMetadata(config={}, model_index={"_class_name": "GlmImagePipeline"}),
        ModelMetadata(config={}, model_index={"_class_name": "CogVideoXPipeline"}),
        ModelMetadata(config={}, model_index={"_class_name": "CogView3PlusPipeline"}),
        ModelMetadata(config={}, model_index={}),
    ):
        assert describe(meta) is None


def test_model_index_validation_accepts_cogview4_and_rejects_mismatch() -> None:
    valid = {
        "_class_name": "CogView4Pipeline",
        "text_encoder": ["transformers", "GlmModel"],
        "tokenizer": ["transformers", "PreTrainedTokenizerFast"],
        "transformer": ["diffusers", "CogView4Transformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    }
    validate_model_index(valid)
    bad = {**valid, "text_encoder": ["transformers", "T5EncoderModel"]}
    with pytest.raises(ValueError, match="model_index.text_encoder"):
        validate_model_index(bad)


def test_json_parser_rejects_raw_nul_nan_duplicate_keys_and_surrogates() -> None:
    with pytest.raises(ValueError, match="NUL"):
        parse_json_object_bytes(b'{"a": 1}\x00', "nul_test")
    with pytest.raises(ValueError, match="non-standard JSON"):
        parse_json_object_bytes(b'{"a": NaN}', "nan_test")
    with pytest.raises(ValueError, match="non-standard JSON"):
        parse_json_object_bytes(b'{"a": Infinity}', "inf_test")
    with pytest.raises(ValueError, match="overflows float64"):
        parse_json_object_bytes(b'{"a": 1e309}', "overflow_float_test")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        parse_json_object_bytes(b'{"a": 1, "a": 2}', "dup_test")
    with pytest.raises(ValueError, match="surrogate"):
        parse_json_object_bytes(b'{"a": "\\uD800"}', "surrogate_test")
    assert parse_json_object_bytes(b'{"ok": "\\uD83D\\uDE00"}', "pair") == {"ok": "\U0001f600"}


def test_text_encoder_config_contract_and_rejections() -> None:
    pinned = {
        "architectures": ["GlmModel"],
        "attention_bias": True,
        "attention_dropout": 0.0,
        "eos_token_id": [151329, 151336, 151338],
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "intermediate_size": 13696,
        "max_position_embeddings": 8192,
        "model_type": "glm",
        "num_attention_heads": 32,
        "num_hidden_layers": 40,
        "num_key_value_heads": 2,
        "pad_token_id": 151329,
        "partial_rotary_factor": 0.5,
        "rms_norm_eps": 1.5625e-7,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "vocab_size": 151552,
    }
    cfg = parse_text_encoder_config(pinned)
    assert cfg.rotary_dim == 64
    assert cfg.active_layers == 39

    # Omitted GlmConfig fields match upstream defaults; omitted head_dim stays 128 even when hidden_size differs.
    omitted_cfg = parse_text_encoder_config({"model_type": "glm"})
    assert omitted_cfg.hidden_size == 4096 and omitted_cfg.num_hidden_layers == 40
    override_cfg = parse_text_encoder_config(
        {"model_type": "glm", "hidden_size": 1024, "num_attention_heads": 16}
    )
    assert override_cfg.head_dim == 128

    # FP32 RoPE last-position angle overflow (finite in float64, overflows in float32) is rejected.
    with pytest.raises(ValueError, match="rope_theta"):
        parse_text_encoder_config(
            {
                **pinned,
                "rope_theta": 1.0e-36,
                "max_position_embeddings": 100000,
            }
        )

    # Also accepts rope_parameters dict when consistent, rejects disagreement.
    with_rp = {
        **pinned,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
        },
    }
    assert parse_text_encoder_config(with_rp).rotary_dim == 64

    bad_rp = {
        **pinned,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 50000.0,
            "partial_rotary_factor": 0.5,
        },
    }
    with pytest.raises(ValueError, match="disagrees"):
        parse_text_encoder_config(bad_rp)

    # Legacy rope_parameters.type alias ("linear", "dynamic", etc.) is rejected.
    with pytest.raises(ValueError, match="rope_type"):
        parse_text_encoder_config({**pinned, "rope_parameters": {"type": "linear"}})

    for patch, match in (
        ({"num_hidden_layers": 1}, "num_hidden_layers"),
        ({"num_hidden_layers": 40.0}, "integer"),
        ({"num_key_value_heads": True}, "integer"),
        ({"rms_norm_eps": 1e-50}, "float32"),
        ({"rope_theta": 1e-50}, "float32"),
        ({"eos_token_id": None}, "integer"),
    ):
        with pytest.raises(ValueError, match=match):
            parse_text_encoder_config({**pinned, **patch})


def test_dit_vae_scheduler_and_geometry_contracts() -> None:
    dit = parse_dit_config(
        {
            "_class_name": "CogView4Transformer2DModel",
            "attention_head_dim": 128,
            "condition_dim": 256,
            "in_channels": 16,
            "num_attention_heads": 32,
            "num_layers": 28,
            "out_channels": 16,
            "patch_size": 2,
            "pos_embed_max_size": 128,
            "rope_axes_dim": [256, 256],
            "sample_size": 128,
            "text_embed_dim": 4096,
            "time_embed_dim": 512,
        }
    )
    assert dit.inner_dim == 4096 and dit.pooled_projection_dim == 1536

    vae = parse_vae_config(
        {
            "_class_name": "AutoencoderKL",
            "act_fn": "silu",
            "block_out_channels": [128, 512, 1024, 1024],
            "force_upcast": True,
            "in_channels": 3,
            "latent_channels": 16,
            "latents_mean": None,
            "latents_std": None,
            "layers_per_block": 3,
            "mid_block_add_attention": False,
            "norm_num_groups": 32,
            "out_channels": 3,
            "scaling_factor": 1.0,
            "shift_factor": 0.0,
            "up_block_types": ["UpDecoderBlock2D"] * 4,
            "use_post_quant_conv": False,
            "use_quant_conv": False,
        }
    )
    assert vae.spatial_scale == 8

    sched = parse_scheduler_config(
        {
            "_class_name": "FlowMatchEulerDiscreteScheduler",
            "base_image_seq_len": 256,
            "base_shift": 0.25,
            "invert_sigmas": False,
            "max_image_seq_len": 4096,
            "max_shift": 0.75,
            "num_train_timesteps": 1000,
            "shift": 1.0,
            "shift_terminal": None,
            "time_shift_type": "linear",
            "use_beta_sigmas": False,
            "use_dynamic_shifting": True,
            "use_exponential_sigmas": False,
            "use_karras_sigmas": False,
        }
    )

    # Non-16-aligned max_sequence_length=100 rounds max_padded_seq_len up to 112.
    geom = resolve_geometry(
        1280,
        720,
        100,
        dit_config=dit,
        vae_scale=vae.spatial_scale,
        text_max_pos=8192,
        template_fixed_tokens=2,
    )
    assert (geom.patch_height, geom.patch_width) == (80, 45)
    assert geom.max_padded_seq_len == 112

    with pytest.raises(ValueError, match="divisible by 16"):
        resolve_geometry(
            500, 512, 256, dit_config=dit, vae_scale=8, text_max_pos=8192, template_fixed_tokens=2
        )
    with pytest.raises(ValueError, match="max_position_embeddings"):
        resolve_geometry(
            512, 512, 8185, dit_config=dit, vae_scale=8, text_max_pos=8190, template_fixed_tokens=2
        )

    # Reject VAE scaling_factor whose float32 reciprocal overflows, or >7 blocks (spatial_scale > 64).
    with pytest.raises(ValueError, match="reciprocal"):
        parse_vae_config(
            {
                "_class_name": "AutoencoderKL",
                "mid_block_add_attention": False,
                "use_post_quant_conv": False,
                "scaling_factor": 1.0e-38 * 0.1,
            }
        )
    with pytest.raises(ValueError, match="spatial_scale"):
        parse_vae_config(
            {
                "_class_name": "AutoencoderKL",
                "block_out_channels": [32] * 8,
                "mid_block_add_attention": False,
                "use_post_quant_conv": False,
            }
        )
    # Omitted up_block_types matches Diffusers default ("UpDecoderBlock2D",) (1 block OK, 2 blocks rejected).
    assert (
        parse_vae_config(
            {
                "_class_name": "AutoencoderKL",
                "block_out_channels": [64],
                "mid_block_add_attention": False,
                "use_post_quant_conv": False,
            }
        ).spatial_scale
        == 1
    )
    with pytest.raises(ValueError, match="up_block_types"):
        parse_vae_config(
            {
                "_class_name": "AutoencoderKL",
                "block_out_channels": [64, 128],
                "mid_block_add_attention": False,
                "use_post_quant_conv": False,
            }
        )
    # Omitted max_image_seq_len (default 4096) is rejected when base_image_seq_len > 4096.
    with pytest.raises(ValueError, match="max_image_seq_len"):
        parse_scheduler_config(
            {
                "_class_name": "FlowMatchEulerDiscreteScheduler",
                "base_image_seq_len": 8192,
                "use_dynamic_shifting": True,
                "time_shift_type": "linear",
            }
        )
    # Reject image_height < 16 even when stride < 16, and reject > 65536 image patch tokens.
    small_dit = parse_dit_config(
        {
            "_class_name": "CogView4Transformer2DModel",
            "patch_size": 1,
            "pos_embed_max_size": 4096,
            "rope_axes_dim": [4096, 4096],
        }
    )
    with pytest.raises(ValueError, match="image_height"):
        resolve_geometry(
            8, 16, 64, dit_config=small_dit, vae_scale=4, text_max_pos=8192, template_fixed_tokens=2
        )
    with pytest.raises(ValueError, match="patch token count"):
        resolve_geometry(
            1024,
            1024,
            64,
            dit_config=small_dit,
            vae_scale=1,
            text_max_pos=8192,
            template_fixed_tokens=2,
        )

    ts, sigmas = compute_t2i_schedule(50, 4096, sched)
    assert len(ts) == 50 and len(sigmas) == 51
    assert ts[0] == 1000.0 and ts[-1] == 1.0 and sigmas[0] == 1.0 and sigmas[-1] == 0.0
    assert compute_t2i_schedule(1, 1024, sched)[0] == [1000.0]
    with pytest.raises(ValueError, match="num_steps"):
        compute_t2i_schedule(1001, 1024, sched)
    # Large max_shift saturating float32 sigmas to 1.0 must be rejected.
    flat_sched = parse_scheduler_config(
        {
            "_class_name": "FlowMatchEulerDiscreteScheduler",
            "use_dynamic_shifting": True,
            "time_shift_type": "linear",
            "base_shift": 1.0,
            "max_shift": 1.0e20,
        }
    )
    with pytest.raises(ValueError, match="sigmas"):
        compute_t2i_schedule(10, 1024, flat_sched)


def test_tokenizer_contract_and_template_single_op_guard(tmp_path: Path) -> None:
    tok_raw = _valid_tokenizer_json()
    _, prefix, suffix = validate_tokenizer_json(tok_raw, 300)
    assert prefix == (257, 258) and suffix == ()

    # Reject multi-operation item in TemplateProcessing.single.
    bad_tp = json.loads(json.dumps(tok_raw))
    bad_tp["post_processor"]["processors"][1]["single"][0] = {
        "SpecialToken": {"id": "[gMASK]", "type_id": 0},
        "Sequence": {"id": "A", "type_id": 0},
    }
    with pytest.raises(ValueError, match="single-operation"):
        validate_tokenizer_json(bad_tp, 300)

    # Reject repeated TemplateProcessing SpecialToken items expanding prefix beyond 64 IDs.
    huge_tpl = json.loads(json.dumps(tok_raw))
    huge_tpl["post_processor"]["processors"][1]["single"] = [
        {"SpecialToken": {"id": "[gMASK]", "type_id": 0}} for _ in range(65)
    ] + [{"Sequence": {"id": "A", "type_id": 0}}]
    with pytest.raises(ValueError, match="limit 64"):
        validate_tokenizer_json(huge_tpl, 300)

    # TemplateProcessing type_id accepts 65535 and rejects 65536 (matching C++ runtime).
    max_tid_tpl = json.loads(json.dumps(tok_raw))
    max_tid_tpl["post_processor"]["processors"][1]["single"][0]["SpecialToken"]["type_id"] = 65535
    validate_tokenizer_json(max_tid_tpl, 300)
    bad_tid_tpl = json.loads(json.dumps(tok_raw))
    bad_tid_tpl["post_processor"]["processors"][1]["single"][0]["SpecialToken"]["type_id"] = 65536
    with pytest.raises(ValueError, match="type_id"):
        validate_tokenizer_json(bad_tid_tpl, 300)

    # Reject mismatched pad_token in tokenizer_config.json.
    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text(json.dumps(tok_raw), encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps({"pad_token": "<sop>", "padding_side": "left"}), encoding="utf-8"
    )
    te_cfg = parse_text_encoder_config(
        {
            "model_type": "glm",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 300,
            "pad_token_id": 256,
        }
    )
    with pytest.raises(ValueError, match="pad_token"):
        validate_tokenizer_dir(tok_dir, te_cfg)

    # Reject truncation_side != 'right'.
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {"pad_token": "<|endoftext|>", "padding_side": "left", "truncation_side": "left"}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="truncation_side"):
        validate_tokenizer_dir(tok_dir, te_cfg)

    # Reject split_special_tokens=True.
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "pad_token": "<|endoftext|>",
                "padding_side": "left",
                "split_special_tokens": True,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="split_special_tokens"):
        validate_tokenizer_dir(tok_dir, te_cfg)

    # Reject extra special token in tokenizer_config.json absent from tokenizer.json added_tokens.
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "pad_token": "<|endoftext|>",
                "padding_side": "left",
                "additional_special_tokens": ["<|unlisted_special|>"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="absent from tokenizer.json"):
        validate_tokenizer_dir(tok_dir, te_cfg)

    # Reject added_tokens_decoder id override disagreeing with tokenizer.json.
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "pad_token": "<|endoftext|>",
                "padding_side": "left",
                "added_tokens_decoder": {
                    "257": {
                        "content": "<|endoftext|>",
                        "lstrip": False,
                        "rstrip": False,
                        "single_word": False,
                        "normalized": False,
                        "special": True,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disagrees"):
        validate_tokenizer_dir(tok_dir, te_cfg)

    # Reject non-canonical added_tokens_decoder keys ("0256") and conflicting special_tokens_map.json.
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "pad_token": "<|endoftext|>",
                "padding_side": "left",
                "added_tokens_decoder": {"0256": {"content": "<|endoftext|>", "special": True}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="canonical ASCII decimal"):
        validate_tokenizer_dir(tok_dir, te_cfg)

    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps({"pad_token": "<|endoftext|>", "padding_side": "left"}),
        encoding="utf-8",
    )
    (tok_dir / "special_tokens_map.json").write_text(
        json.dumps({"pad_token": "<sop>"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disagrees with tokenizer_config.json"):
        validate_tokenizer_dir(tok_dir, te_cfg)


def test_build_rejects_unsupported_request_options(tmp_path: Path) -> None:
    base = dict(
        family="cogview4",
        model_dir=str(tmp_path),
        output_path=str(tmp_path / "out.bundle"),
        task="text_to_image",
        backend="trt",
        precision="bf16",
        dynamic_kv_cache=False,
        video_num_frames=None,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        quantization=None,
        fp32_layers=(),
        mtp_seq_len=None,
        max_prefill_tokens=None,
        image_height=512,
        image_width=512,
        max_sequence_length=256,
        verbose=False,
    )
    for override, exc_type in (
        ({"precision": "fp16"}, ValueError),
        ({"task": "text_continuation"}, ValueError),
        ({"backend": "rtx"}, ValueError),
        ({"tensor_parallel_size": 2}, NotImplementedError),
        ({"context_parallel_size": 2}, NotImplementedError),
        ({"max_batch_size": 2}, NotImplementedError),
        ({"quantization": "fp8"}, NotImplementedError),
    ):
        req = SimpleNamespace(**{**base, **override})
        with pytest.raises(exc_type):
            build(req, None)  # type: ignore[arg-type]


def test_unicode_tables_generator_produces_valid_header(tmp_path: Path) -> None:
    from families.cogview4.tools.generate_unicode_tables import generate

    generated = tmp_path / "unicode_tables.h"
    generate(generated)
    gen_text = generated.read_text(encoding="utf-8")
    checked_in = (Path(__file__).resolve().parents[1] / "runtime" / "unicode_tables.h").read_text(
        encoding="utf-8"
    )
    pair_re = re.compile(r"\{0x([0-9A-Fa-f]+)u,\s*0x([0-9A-Fa-f]+)u\}")
    for text in (gen_text, checked_in):
        total = 0
        for table in ("kLetters", "kNumbers", "kSpaces"):
            m = re.search(rf"constexpr Range {table}\[\]\s*=\s*\{{(.*?)\}};", text, flags=re.S)
            assert m is not None
            pairs = [(int(a, 16), int(b, 16)) for a, b in pair_re.findall(m.group(1))]
            assert len(pairs) >= 5
            prev_hi = -1
            for lo, hi in pairs:
                assert lo <= hi
                assert prev_hi < lo
                prev_hi = hi
            total += len(pairs)
        assert total > 500
