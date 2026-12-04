# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and reference-math parity tests for GLM-Image."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from families.glm_image.config import (
    SchedulerConfig,
    compute_t2i_schedule,
    extract_glyph_texts,
    parse_ar_text_config,
    parse_byt5_config,
    parse_dit_config,
    parse_scheduler_config,
    parse_vae_config,
)
from families.glm_image.weights import inspect_headers, validate_expected_tensors


def test_schedule_matches_numpy_linspace_truncation_for_range_of_steps() -> None:
    sched = SchedulerConfig(
        num_train_timesteps=1000,
        base_image_seq_len=256,
        max_image_seq_len=4096,
        base_shift=0.25,
        max_shift=0.75,
        shift=1.0,
        use_dynamic_shifting=True,
        time_shift_type="linear",
    )
    for steps in (1, 2, 10, 20, 30, 50, 100):
        ts, sigmas = compute_t2i_schedule(steps, 1024, sched)
        ref_t = np.linspace(1000.0, 1.0, steps + 1)[:-1].astype(np.int64).astype(np.float32)
        np.testing.assert_allclose(np.asarray(ts, dtype=np.float32), ref_t, rtol=0.0, atol=0.0)
        mu = math.sqrt(1024 / 256.0) * 0.75 + 0.25
        ref_s = ref_t / 1000.0
        ref_shifted = np.concatenate(
            [mu / (mu + (1.0 / ref_s - 1.0)), np.array([0.0], dtype=np.float32)]
        )
        np.testing.assert_allclose(
            np.asarray(sigmas, dtype=np.float32), ref_shifted, rtol=1e-6, atol=1e-6
        )


def test_extract_glyph_texts_handles_unicode_and_multiple_quotes() -> None:
    prompt = "Poster with 'First' and \u201cSecond\u201d and \"Third\" and \u300c\u56db\u300d"
    assert extract_glyph_texts(prompt) == ["First", "Second", "Third", "\u56db"]
    assert extract_glyph_texts("A snowy mountain at sunrise") == [""]


def test_safetensors_header_validation_rejects_wrong_shape_and_dtype(tmp_path: Path) -> None:
    from safetensors.numpy import save_file

    comp = tmp_path / "comp"
    comp.mkdir()
    save_file(
        {"a": np.zeros((4, 8), dtype=np.float32), "b": np.zeros((4,), dtype=np.int32)},
        str(comp / "model.safetensors"),
    )

    with pytest.raises(ValueError, match="unsupported dtype"):
        inspect_headers(comp)

    save_file({"a": np.zeros((4, 8), dtype=np.float32)}, str(comp / "model.safetensors"))
    validate_expected_tensors(comp, {"a": (4, 8)})
    with pytest.raises(ValueError, match="shape"):
        validate_expected_tensors(comp, {"a": (4, 16)})
    with pytest.raises(KeyError, match="missing required tensor"):
        validate_expected_tensors(comp, {"missing": (1,)})

    # Reject non-integer / boolean / string tensor dimensions in safetensors headers.
    import json
    import struct

    for bad_shape in ([4.5, 8], [True, 8], ["4", 8], [-1, 8]):
        bad_dir = tmp_path / f"bad_shape_{type(bad_shape[0]).__name__}_{bad_shape[0]}"
        bad_dir.mkdir()
        hdr = json.dumps(
            {"a": {"dtype": "F32", "shape": bad_shape, "data_offsets": [0, 128]}}
        ).encode()
        (bad_dir / "model.safetensors").write_bytes(
            struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 128
        )
        with pytest.raises(ValueError, match="dimension"):
            inspect_headers(bad_dir)

    # Reject shard path traversal (../ and absolute paths) in safetensors index files.
    for idx_i, bad_shard in enumerate(("../outside.safetensors", "/etc/passwd")):
        trav_dir = tmp_path / f"trav_{idx_i}"
        trav_dir.mkdir()
        (trav_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": bad_shard}}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="escapes"):
            inspect_headers(trav_dir)

    # Sharded checkpoint opened via relative Path(".") must succeed.
    rel_dir = tmp_path / "rel_sharded"
    rel_dir.mkdir()
    save_file({"w": np.zeros((2, 2), dtype=np.float32)}, str(rel_dir / "part-01.safetensors"))
    (rel_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "part-01.safetensors"}}), encoding="utf-8"
    )
    import os

    old_cwd = os.getcwd()
    try:
        os.chdir(rel_dir)
        assert inspect_headers(Path(".")) == {"w": ("F32", (2, 2))}
    finally:
        os.chdir(old_cwd)


def test_real_checkpoint_parsers_accept_official_glm_image_config() -> None:
    # Exact config dicts of zai-org/GLM-Image @ 2c433cc0.
    ar_cfg = parse_ar_text_config(
        {
            "architectures": ["GlmImageForConditionalGeneration"],
            "image_start_token_id": 16384,
            "image_end_token_id": 16385,
            "image_token_id": 167855,
            "model_type": "glm_image",
            "text_config": {
                "attention_dropout": 0.0,
                "eos_token_id": 16385,
                "pad_token_id": 167841,
                "hidden_act": "silu",
                "hidden_size": 4096,
                "intermediate_size": 13696,
                "max_position_embeddings": 131072,
                "model_type": "glm_image_text",
                "num_attention_heads": 32,
                "num_hidden_layers": 40,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-5,
                "rope_parameters": {
                    "rope_theta": 10000,
                    "rope_type": "default",
                    "mrope_section": [8, 12, 12],
                    "partial_rotary_factor": 0.5,
                },
                "vision_vocab_size": 16512,
                "vocab_size": 168064,
            },
        }
    )
    byt5_cfg = parse_byt5_config(
        {
            "model_type": "t5",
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
            "vocab_size": 384,
            "feed_forward_proj": "gated-gelu",
            "dense_act_fn": "gelu_new",
            "is_gated_act": True,
        }
    )
    dit_cfg = parse_dit_config(
        {
            "_class_name": "GlmImageTransformer2DModel",
            "attention_head_dim": 128,
            "condition_dim": 256,
            "in_channels": 16,
            "num_attention_heads": 32,
            "num_layers": 30,
            "out_channels": 16,
            "patch_size": 2,
            "prior_vq_quantizer_codebook_size": 16384,
            "text_embed_dim": 1472,
            "time_embed_dim": 512,
        }
    )
    pinned_mean = [
        -0.2080078125,
        1.875,
        -0.470703125,
        -1.265625,
        -1.421875,
        0.77734375,
        -0.3671875,
        -0.9453125,
        0.318359375,
        0.7734375,
        -0.1884765625,
        -0.022216796875,
        -0.220703125,
        -1.59375,
        -0.81640625,
        -0.255859375,
    ]
    pinned_std = [
        3.0625,
        2.203125,
        2.265625,
        4.84375,
        2.5,
        3.9375,
        2.203125,
        3.03125,
        2.1875,
        2.046875,
        2.71875,
        2.390625,
        2.390625,
        2.453125,
        2.25,
        2.15625,
    ]
    vae_cfg = parse_vae_config(
        {
            "_class_name": "AutoencoderKL",
            "act_fn": "silu",
            "block_out_channels": [128, 512, 1024, 1024],
            "force_upcast": True,
            "in_channels": 3,
            "latent_channels": 16,
            "latents_mean": pinned_mean,
            "latents_std": pinned_std,
            "layers_per_block": 3,
            "mid_block_add_attention": False,
            "norm_num_groups": 32,
            "out_channels": 3,
            "up_block_types": ["UpDecoderBlock2D"] * 4,
            "use_post_quant_conv": False,
        }
    )
    assert list(vae_cfg.latents_mean) == pinned_mean
    assert list(vae_cfg.latents_std) == pinned_std
    sched_cfg = parse_scheduler_config(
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
            "stochastic_sampling": False,
            "time_shift_type": "linear",
            "use_beta_sigmas": False,
            "use_dynamic_shifting": True,
            "use_exponential_sigmas": False,
            "use_karras_sigmas": False,
        }
    )
    assert ar_cfg.hidden_size == 4096 and byt5_cfg.d_model == dit_cfg.text_embed_dim
    assert vae_cfg.spatial_scale == 8 and sched_cfg.num_train_timesteps == 1000
    assert json.loads('{"a": 1}')["a"] == 1
