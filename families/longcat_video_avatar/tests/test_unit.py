# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for the longcat_video_avatar builder and checkpoint logic."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

from families.longcat_video_avatar.checkpoint import (
    SafetensorsStore,
    bf16_u16_to_f32,
    compute_mel_filterbank_slaney,
    compute_rope_3d_cos_sin,
    distill_sigmas_and_timesteps,
    f32_to_bf16_u16,
    load_lora_matrices,
    lora_key_prefix,
)
from families.longcat_video_avatar.model import _plan_chunk_ranges, build
from families.longcat_video_avatar.text_builder import compute_umt5_relative_position_buckets
from families.longcat_video_avatar.vae_builder import count_vae_decoder_caches
from families.longcat_video_avatar.checkpoint import WanVaeConfig
from tensorrt_model_connect import BuildRequest


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header: dict[str, object] = {}
    body = bytearray()
    for name, (dtype_tag, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        start = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": dtype_tag,
            "shape": list(arr.shape),
            "data_offsets": [start, len(body)],
        }
    header_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(body))


def test_bf16_roundtrip_and_nan() -> None:
    vals = np.array([-3.5, -0.0, 0.0, 1.0, 1.5, 42.25, float("nan")], dtype=np.float32)
    u16 = f32_to_bf16_u16(vals)
    back = bf16_u16_to_f32(u16)
    np.testing.assert_allclose(back[:-1], vals[:-1], rtol=1e-2, atol=1e-3)
    assert math.isnan(float(back[-1]))


def test_distill_schedule_matches_official_8_step_formula() -> None:
    sigmas, timesteps = distill_sigmas_and_timesteps(8, 1000, shift=7.0, use_distill_8=True)
    assert len(sigmas) == 9
    assert len(timesteps) == 8
    raw = [(999.0 - 125.0 * k) / 999.0 for k in range(8)]
    expected_sigmas = [float(7.0 * s / (1.0 + 6.0 * s)) for s in raw]
    expected_sigmas.append(0.0)
    expected_timesteps = [s * 1000.0 for s in expected_sigmas[:-1]]
    np.testing.assert_allclose(sigmas, expected_sigmas, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(timesteps, expected_timesteps, rtol=0.0, atol=1e-2)


def test_rope_3d_cos_sin_shapes_and_unit_norm() -> None:
    cos, sin = compute_rope_3d_cos_sin(4, 6, 8, 128)
    assert cos.shape == (1, 1, 4 * 6 * 8, 128)
    assert sin.shape == (1, 1, 4 * 6 * 8, 128)
    np.testing.assert_allclose(cos * cos + sin * sin, 1.0, atol=1e-5)


def test_umt5_relative_position_buckets_properties() -> None:
    buckets = compute_umt5_relative_position_buckets(32, num_buckets=32, max_distance=128)
    assert buckets.shape == (32, 32)
    assert int(buckets.min()) == 0
    assert int(buckets.max()) < 32
    assert np.all(np.diag(buckets) == 0)
    assert np.all(buckets[0, 1:] >= 16)
    assert np.all(buckets[1:, 0] < 16)


def test_slaney_mel_filterbank_geometry() -> None:
    fb = compute_mel_filterbank_slaney(201, 128, sampling_rate=16000)
    assert fb.shape == (201, 128)
    assert fb.dtype == np.float32
    assert float(fb.min()) >= 0.0
    assert np.all(fb.sum(axis=0) > 0.0)


def test_vae_decoder_cache_count_matches_wan21() -> None:
    cfg = WanVaeConfig(
        base_dim=96,
        z_dim=16,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        temperal_downsample=(False, True, True),
        scale_factor_temporal=4,
        scale_factor_spatial=8,
        latents_mean=(0.0,) * 16,
        latents_std=(1.0,) * 16,
    )
    assert count_vae_decoder_caches(cfg) == 32


def test_safetensors_store_and_dual_block_lora_loader(tmp_path: Path) -> None:
    p = lora_key_prefix("blocks.0.attn.qkv")
    _write_safetensors(
        tmp_path / "lora.safetensors",
        {
            f"{p}.lora_down.weight": ("F32", np.ones((12, 8), dtype=np.float32)),
            f"{p}.lora_up.blocks.0.weight": ("F32", np.full((8, 4), 2.0, dtype=np.float32)),
            f"{p}.lora_up.blocks.1.weight": ("F32", np.full((8, 4), 3.0, dtype=np.float32)),
            f"{p}.lora_up.blocks.2.weight": ("F32", np.full((8, 4), 4.0, dtype=np.float32)),
            f"{p}.alpha_scale": ("F32", np.array([0.5], dtype=np.float32)),
        },
    )
    with SafetensorsStore(tmp_path, single_file="lora.safetensors") as store:
        loaded = load_lora_matrices(store, "blocks.0.attn.qkv")
        assert loaded is not None
        down, up_blocks, alpha_scale = loaded
        assert down.shape == (12, 8)
        assert len(up_blocks) == 3
        np.testing.assert_allclose(up_blocks[0], 2.0)
        np.testing.assert_allclose(up_blocks[1], 3.0)
        np.testing.assert_allclose(up_blocks[2], 4.0)
        assert alpha_scale == pytest.approx(0.5)
        assert load_lora_matrices(store, "blocks.0.cross_attn.proj") is None


def test_plan_chunk_ranges_and_request_validation(tmp_path: Path) -> None:
    assert _plan_chunk_ranges(48, 8) == [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40), (40, 48)]
    assert _plan_chunk_ranges(24, 12) == [(0, 12), (12, 24)]

    bad_req = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="longcat_video_avatar",
        task="text_to_video",
        precision="bf16",
    )
    with pytest.raises(ValueError, match="does not support task"):
        build(bad_req, writer=None)

    bad_prec = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="longcat_video_avatar",
        task="audio_image_text_to_video",
        precision="fp16",
    )
    with pytest.raises(NotImplementedError, match="precision='bf16'"):
        build(bad_prec, writer=None)

    bad_dim = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="longcat_video_avatar",
        task="audio_image_text_to_video",
        precision="bf16",
        image_height=99999,
    )
    with pytest.raises(ValueError, match="image_height"):
        build(bad_dim, writer=None)


def test_safetensors_validation_rejects_corrupt_files(tmp_path: Path) -> None:
    # Truncated header
    (tmp_path / "trunc.safetensors").write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="Truncated safetensors"):
        SafetensorsStore(tmp_path, single_file="trunc.safetensors")

    # Misaligned / out-of-bounds data_offsets
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 100]}}).encode()
    (tmp_path / "oob.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 8)
    with pytest.raises(ValueError, match="Out-of-bounds"):
        SafetensorsStore(tmp_path, single_file="oob.safetensors")

    # Duplicate tensor across shards
    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    _write_safetensors(dup_dir / "s1.safetensors", {"a": ("F32", np.ones((2,), dtype=np.float32))})
    _write_safetensors(dup_dir / "s2.safetensors", {"a": ("F32", np.ones((2,), dtype=np.float32))})
    with pytest.raises(ValueError, match="Duplicate safetensors tensor"):
        SafetensorsStore(dup_dir)


def test_tokenizer_validation_and_lora_validation(tmp_path: Path) -> None:
    from families.longcat_video_avatar.checkpoint import validate_tokenizer_json

    bad_tok = tmp_path / "bad_tok.json"
    bad_tok.write_text(
        json.dumps(
            {
                "normalizer": {"type": "Lowercase"},
                "model": {
                    "type": "Unigram",
                    "unk_id": 2,
                    "vocab": [["<pad>", 0], ["</s>", 0], ["<unk>", 0]],
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="normalizer"):
        validate_tokenizer_json(bad_tok.read_bytes(), vocab_limit=3, eos_id=1, pad_id=0)

    # Corrupt LoRA with NaN alpha_scale
    p = lora_key_prefix("blocks.0.attn.qkv")
    _write_safetensors(
        tmp_path / "bad_lora.safetensors",
        {
            f"{p}.lora_down.weight": ("F32", np.ones((4, 2), dtype=np.float32)),
            f"{p}.lora_up.blocks.0.weight": ("F32", np.ones((2, 4), dtype=np.float32)),
            f"{p}.alpha_scale": ("F32", np.array([float("nan")], dtype=np.float32)),
        },
    )
    with SafetensorsStore(tmp_path, single_file="bad_lora.safetensors") as store:
        with pytest.raises(ValueError, match="alpha_scale"):
            load_lora_matrices(store, "blocks.0.attn.qkv")


def test_safetensors_rejects_duplicate_json_key_overlap_and_gap(tmp_path: Path) -> None:
    # Duplicate JSON key within a single shard
    raw_hdr = (
        b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},'
        b'"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    )
    (tmp_path / "dup_key.safetensors").write_bytes(
        struct.pack("<Q", len(raw_hdr)) + raw_hdr + b"\x00" * 4
    )
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        SafetensorsStore(tmp_path, single_file="dup_key.safetensors")

    # Overlapping data_offsets
    ov_hdr = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
        }
    ).encode()
    (tmp_path / "overlap.safetensors").write_bytes(
        struct.pack("<Q", len(ov_hdr)) + ov_hdr + b"\x00" * 12
    )
    with pytest.raises(ValueError, match="Overlapping safetensors"):
        SafetensorsStore(tmp_path, single_file="overlap.safetensors")

    # Gap / trailing bytes in payload
    gap_hdr = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
        }
    ).encode()
    (tmp_path / "gap.safetensors").write_bytes(
        struct.pack("<Q", len(gap_hdr)) + gap_hdr + b"\x00" * 12
    )
    with pytest.raises(ValueError, match="Gap in safetensors"):
        SafetensorsStore(tmp_path, single_file="gap.safetensors")

    tail_hdr = json.dumps({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    (tmp_path / "tail.safetensors").write_bytes(
        struct.pack("<Q", len(tail_hdr)) + tail_hdr + b"\x00" * 8
    )
    with pytest.raises(ValueError, match="Incomplete safetensors"):
        SafetensorsStore(tmp_path, single_file="tail.safetensors")


def test_tokenizer_strict_layout_and_duplicate_added_tokens() -> None:
    from families.longcat_video_avatar.checkpoint import validate_tokenizer_json

    base_model = {
        "type": "Unigram",
        "unk_id": 2,
        "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]],
    }
    valid_pre = {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"}
    valid_norm = {"type": "NFKC"}

    # Null normalizer rejected
    with pytest.raises(ValueError, match="normalizer"):
        validate_tokenizer_json(
            json.dumps(
                {"normalizer": None, "pre_tokenizer": valid_pre, "model": base_model}
            ).encode(),
            vocab_limit=3,
            eos_id=1,
            pad_id=0,
        )
    # Strip normalizer rejected
    with pytest.raises(ValueError, match="normalizer"):
        validate_tokenizer_json(
            json.dumps(
                {"normalizer": {"type": "Strip"}, "pre_tokenizer": valid_pre, "model": base_model}
            ).encode(),
            vocab_limit=3,
            eos_id=1,
            pad_id=0,
        )
    # Missing pre_tokenizer rejected
    with pytest.raises(ValueError, match="pre_tokenizer"):
        validate_tokenizer_json(
            json.dumps(
                {"normalizer": valid_norm, "pre_tokenizer": None, "model": base_model}
            ).encode(),
            vocab_limit=3,
            eos_id=1,
            pad_id=0,
        )
    # Duplicate added_token id rejected
    with pytest.raises(ValueError, match="Duplicate added_token id"):
        validate_tokenizer_json(
            json.dumps(
                {
                    "normalizer": valid_norm,
                    "pre_tokenizer": valid_pre,
                    "model": base_model,
                    "added_tokens": [
                        {"id": 1, "content": "</s>", "special": True},
                        {"id": 1, "content": "<eos>", "special": True},
                    ],
                }
            ).encode(),
            vocab_limit=3,
            eos_id=1,
            pad_id=0,
        )
    # Duplicate added_token content rejected
    with pytest.raises(ValueError, match="Duplicate added_token content"):
        validate_tokenizer_json(
            json.dumps(
                {
                    "normalizer": valid_norm,
                    "pre_tokenizer": valid_pre,
                    "model": base_model,
                    "added_tokens": [
                        {"id": 1, "content": "</s>", "special": True},
                        {"id": 3, "content": "</s>", "special": True},
                    ],
                }
            ).encode(),
            vocab_limit=4,
            eos_id=1,
            pad_id=0,
        )


def test_resolve_base_video_dir_explicit_and_sibling(tmp_path: Path) -> None:
    from families.longcat_video_avatar.checkpoint import resolve_base_video_dir

    avatar = tmp_path / "LongCat-Video-Avatar-1.6"
    avatar.mkdir()
    sibling = tmp_path / "LongCat-Video"
    (sibling / "tokenizer").mkdir(parents=True)
    (sibling / "text_encoder").mkdir(parents=True)
    (sibling / "vae").mkdir(parents=True)
    (sibling / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
    (sibling / "text_encoder" / "config.json").write_text("{}", encoding="utf-8")
    (sibling / "text_encoder" / "model.safetensors").write_bytes(b"")
    (sibling / "vae" / "config.json").write_text("{}", encoding="utf-8")
    (sibling / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"")

    assert resolve_base_video_dir(avatar) == sibling
    assert resolve_base_video_dir(avatar, base_dir=sibling) == sibling

    # Missing tokenizer.json makes companion incomplete
    (sibling / "tokenizer" / "tokenizer.json").unlink()
    with pytest.raises(FileNotFoundError, match=r"tokenizer/tokenizer\.json"):
        resolve_base_video_dir(avatar, base_dir=sibling)

    bad_dir = tmp_path / "missing_base"
    with pytest.raises(FileNotFoundError, match="Companion base directory"):
        resolve_base_video_dir(avatar, base_dir=bad_dir)


def test_runtime_config_prevalidation_rejects_out_of_range_shift_and_mismatches() -> None:
    from families.longcat_video_avatar.model import _validate_runtime_config

    valid = {
        "schema_version": 1,
        "family": "longcat_video_avatar",
        "task": "audio_image_text_to_video",
        "precision": "bf16",
        "height": 480,
        "width": 832,
        "num_frames": 93,
        "num_latent_frames": 24,
        "h_lat": 60,
        "w_lat": 104,
        "fps": 25.0,
        "default_num_steps": 8,
        "distill_mix_steps": 4,
        "distill_mix_alpha": 1.0,
        "num_train_timesteps": 1000,
        "flow_shift": 7.0,
        "max_sequence_length": 512,
        "umt5_vocab_size": 256384,
        "umt5_d_model": 4096,
        "umt5_eos_id": 1,
        "umt5_pad_id": 0,
        "umt5_chunks": 2,
        "whisper_d_model": 1280,
        "whisper_num_mel_bins": 128,
        "whisper_max_source_positions": 1500,
        "whisper_sampling_rate": 16000,
        "whisper_n_fft": 400,
        "whisper_hop_length": 160,
        "whisper_chunk_length_s": 30,
        "audio_window": 5,
        "audio_blocks": 5,
        "audio_channels": 1280,
        "audio_context_tokens": 32,
        "audio_output_dim": 768,
        "vae_z_dim": 16,
        "vae_base_dim": 96,
        "vae_dim_mult": [1, 2, 4, 4],
        "vae_num_res_blocks": 2,
        "vae_temperal_downsample": [False, True, True],
        "vae_scale_temporal": 4,
        "vae_scale_spatial": 8,
        "vae_decoder_caches": 32,
        "dit_hidden_size": 4096,
        "dit_adaln_tembed_dim": 512,
        "dit_patch_size": [1, 2, 2],
        "dit_chunks": 6,
    }
    _validate_runtime_config(valid)

    bad_shift = dict(valid, flow_shift=101.0)
    with pytest.raises(ValueError, match="flow_shift"):
        _validate_runtime_config(bad_shift)

    bad_frames = dict(valid, num_frames=92)
    with pytest.raises(ValueError, match="num_frames"):
        _validate_runtime_config(bad_frames)

    bad_mel = dict(valid, whisper_n_fft=4096, whisper_num_mel_bins=512)
    with pytest.raises(ValueError, match="mel filterbank size"):
        _validate_runtime_config(bad_mel)


def test_checkpoint_preflight_checks_vae_stats_umt5_bias_and_lora_rules(tmp_path: Path) -> None:
    from families.longcat_video_avatar.checkpoint import (
        CheckpointConfig,
        DiTConfig,
        SchedulerConfig,
        UMT5Config,
        WhisperConfig,
        load_and_validate_checkpoint,
        parse_dit_config,
        validate_checkpoint_tensors,
    )

    # 1. Zero / subnormal FP32 VAE latents_std rejected at config parse time
    def _make_minimal_dirs(latents_std: list[float]) -> tuple[Path, Path]:
        av = tmp_path / f"av_{latents_std[0]}"
        bs = tmp_path / f"bs_{latents_std[0]}"
        for d in (
            av / "base_model",
            av / "whisper-large-v3",
            av / "scheduler",
            av / "loraA",
            av / "loraB",
            bs / "tokenizer",
            bs / "text_encoder",
            bs / "vae",
        ):
            d.mkdir(parents=True, exist_ok=True)
        (av / "base_model" / "config.json").write_text(
            json.dumps(
                {
                    "in_channels": 4,
                    "out_channels": 4,
                    "hidden_size": 32,
                    "depth": 1,
                    "num_heads": 2,
                    "caption_channels": 64,
                    "adaln_tembed_dim": 16,
                    "frequency_embedding_size": 16,
                    "mlp_ratio": 4,
                    "patch_size": [1, 2, 2],
                    "audio_window": 5,
                    "audio_block": 5,
                    "audio_channel": 64,
                    "audio_intermediate_dim": 32,
                    "audio_context_tokens": 2,
                    "output_dim": 16,
                    "vae_scale": 4,
                }
            ),
            encoding="utf-8",
        )
        (av / "whisper-large-v3" / "config.json").write_text(
            json.dumps(
                {
                    "d_model": 64,
                    "encoder_layers": 4,
                    "encoder_attention_heads": 2,
                    "encoder_ffn_dim": 128,
                    "num_mel_bins": 16,
                    "max_source_positions": 50,
                }
            ),
            encoding="utf-8",
        )
        (av / "whisper-large-v3" / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "sampling_rate": 1600,
                    "n_fft": 32,
                    "hop_length": 16,
                    "chunk_length": 1,
                }
            ),
            encoding="utf-8",
        )
        (av / "scheduler" / "scheduler_config.json").write_text(
            json.dumps({"num_train_timesteps": 1000, "shift": 7.0}), encoding="utf-8"
        )
        (bs / "text_encoder" / "config.json").write_text(
            json.dumps(
                {
                    "vocab_size": 16,
                    "d_model": 64,
                    "d_kv": 32,
                    "d_ff": 128,
                    "num_layers": 2,
                    "num_heads": 2,
                    "relative_attention_num_buckets": 8,
                    "relative_attention_max_distance": 32,
                    "layer_norm_epsilon": 1e-6,
                    "eos_token_id": 1,
                    "pad_token_id": 0,
                    "feed_forward_proj": "gated-gelu",
                }
            ),
            encoding="utf-8",
        )
        (bs / "vae" / "config.json").write_text(
            json.dumps(
                {
                    "base_dim": 8,
                    "z_dim": 4,
                    "dim_mult": [1, 1],
                    "num_res_blocks": 1,
                    "temperal_downsample": [True],
                    "latents_mean": [0.0, 0.0, 0.0, 0.0],
                    "latents_std": latents_std,
                }
            ),
            encoding="utf-8",
        )
        (bs / "tokenizer" / "tokenizer.json").write_text(
            json.dumps(
                {
                    "normalizer": {"type": "NFKC"},
                    "pre_tokenizer": {
                        "type": "Metaspace",
                        "replacement": "\u2581",
                        "prepend_scheme": "always",
                    },
                    "model": {
                        "type": "Unigram",
                        "unk_id": 2,
                        "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]],
                    },
                }
            ),
            encoding="utf-8",
        )
        for sub in (av / "base_model", av / "whisper-large-v3", bs / "text_encoder", bs / "vae"):
            _write_safetensors(
                sub / "model.safetensors", {"dummy": ("F32", np.zeros((1,), dtype=np.float32))}
            )
        w1_pref = lora_key_prefix("blocks.0.ffn.w1")
        _write_safetensors(
            av / "loraA" / "lora.safetensors",
            {f"{w1_pref}.lora_down.weight": ("F32", np.zeros((4, 32), dtype=np.float32))},
        )
        _write_safetensors(
            av / "loraB" / "lora.safetensors",
            {f"{w1_pref}.lora_down.weight": ("F32", np.zeros((4, 32), dtype=np.float32))},
        )
        return av, bs

    av0, bs0 = _make_minimal_dirs([0.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="latents_std"):
        load_and_validate_checkpoint(av0, base_dir=bs0)

    av_sub, bs_sub = _make_minimal_dirs([1e-40, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="latents_std"):
        load_and_validate_checkpoint(av_sub, base_dir=bs_sub)

    # 2. UMT5 block-1 missing relative_attention_bias rejected; uneven split LoRA & audio_cross_attn LoRA rejected
    u_cfg = UMT5Config(
        vocab_size=16,
        d_model=64,
        d_kv=32,
        d_ff=128,
        num_layers=2,
        num_heads=2,
        relative_attention_num_buckets=8,
        relative_attention_max_distance=32,
        layer_norm_epsilon=1e-6,
        eos_token_id=1,
        pad_token_id=0,
    )
    w_cfg = WhisperConfig(
        d_model=64,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=128,
        num_mel_bins=16,
        max_source_positions=16,
        sampling_rate=1600,
        n_fft=32,
        hop_length=50,
        chunk_length_s=1,
    )
    v_cfg = WanVaeConfig(
        base_dim=8,
        z_dim=4,
        dim_mult=(1, 1),
        num_res_blocks=1,
        temperal_downsample=(True,),
        scale_factor_temporal=2,
        scale_factor_spatial=2,
        latents_mean=(0.0,) * 4,
        latents_std=(1.0,) * 4,
    )
    d_cfg = DiTConfig(
        in_channels=4,
        out_channels=4,
        hidden_size=32,
        depth=1,
        num_heads=2,
        caption_channels=64,
        adaln_tembed_dim=16,
        frequency_embedding_size=16,
        mlp_ratio=4.0,
        patch_size=(1, 2, 2),
        audio_window=5,
        audio_blocks=5,
        audio_channels=64,
        audio_intermediate_dim=32,
        audio_context_tokens=2,
        audio_output_dim=16,
        vae_scale=4,
        text_tokens_zero_pad=True,
        audio_prenorm=False,
        lora_rank=4,
    )
    ck = CheckpointConfig(
        dit=d_cfg,
        umt5=u_cfg,
        whisper=w_cfg,
        vae=v_cfg,
        scheduler=SchedulerConfig(1000, 7.0),
        avatar_dir=tmp_path,
        base_dir=tmp_path,
    )

    def _f(shape: tuple[int, ...]) -> tuple[str, np.ndarray]:
        return ("F32", np.zeros(shape, dtype=np.float32))

    umt5_tensors: dict[str, tuple[str, np.ndarray]] = {
        "shared.weight": _f((16, 64)),
        "encoder.final_layer_norm.weight": _f((64,)),
    }
    for i in range(2):
        p = f"encoder.block.{i}"
        if i == 0:
            umt5_tensors[f"{p}.layer.0.SelfAttention.relative_attention_bias.weight"] = _f((8, 2))
        umt5_tensors[f"{p}.layer.0.layer_norm.weight"] = _f((64,))
        for nm in ("q", "k", "v", "o"):
            umt5_tensors[f"{p}.layer.0.SelfAttention.{nm}.weight"] = _f((64, 64))
        umt5_tensors[f"{p}.layer.1.layer_norm.weight"] = _f((64,))
        umt5_tensors[f"{p}.layer.1.DenseReluDense.wi_0.weight"] = _f((128, 64))
        umt5_tensors[f"{p}.layer.1.DenseReluDense.wi_1.weight"] = _f((128, 64))
        umt5_tensors[f"{p}.layer.1.DenseReluDense.wo.weight"] = _f((64, 128))

    st_dir = tmp_path / "preflight"
    for sub in ("umt5", "whisper", "vae", "dit", "lora_a", "lora_b"):
        (st_dir / sub).mkdir(parents=True)
    _write_safetensors(st_dir / "umt5" / "model.safetensors", umt5_tensors)
    _write_safetensors(st_dir / "whisper" / "model.safetensors", {"x": _f((1,))})
    _write_safetensors(st_dir / "vae" / "model.safetensors", {"x": _f((1,))})
    _write_safetensors(st_dir / "dit" / "model.safetensors", {"x": _f((1,))})
    _write_safetensors(st_dir / "lora_a" / "lora.safetensors", {"x": _f((1,))})
    _write_safetensors(st_dir / "lora_b" / "lora.safetensors", {"x": _f((1,))})

    stores = {
        "umt5": SafetensorsStore(st_dir / "umt5"),
        "whisper": SafetensorsStore(st_dir / "whisper"),
        "vae": SafetensorsStore(st_dir / "vae"),
        "dit": SafetensorsStore(st_dir / "dit"),
        "lora_a": SafetensorsStore(st_dir / "lora_a", single_file="lora.safetensors"),
        "lora_b": SafetensorsStore(st_dir / "lora_b", single_file="lora.safetensors"),
    }
    try:
        with pytest.raises(
            KeyError,
            match=r"encoder\.block\.1\.layer\.0\.SelfAttention\.relative_attention_bias\.weight",
        ):
            validate_checkpoint_tensors(ck, stores)
    finally:
        for s in stores.values():
            s.close()

    # Now add block 1 bias + full whisper/vae/dit tensors, then test uneven split LoRA and audio_cross_attn LoRA
    umt5_tensors["encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight"] = _f(
        (8, 2)
    )
    _write_safetensors(st_dir / "umt5" / "model.safetensors", umt5_tensors)
    wh_t = {
        "model.encoder.conv1.weight": _f((64, 16, 3)),
        "model.encoder.conv1.bias": _f((64,)),
        "model.encoder.conv2.weight": _f((64, 64, 3)),
        "model.encoder.conv2.bias": _f((64,)),
        "model.encoder.embed_positions.weight": _f((16, 64)),
        "model.encoder.layer_norm.weight": _f((64,)),
        "model.encoder.layer_norm.bias": _f((64,)),
        "model.encoder.layers.0.self_attn_layer_norm.weight": _f((64,)),
        "model.encoder.layers.0.self_attn_layer_norm.bias": _f((64,)),
        "model.encoder.layers.0.self_attn.q_proj.weight": _f((64, 64)),
        "model.encoder.layers.0.self_attn.q_proj.bias": _f((64,)),
        "model.encoder.layers.0.self_attn.k_proj.weight": _f((64, 64)),
        "model.encoder.layers.0.self_attn.v_proj.weight": _f((64, 64)),
        "model.encoder.layers.0.self_attn.v_proj.bias": _f((64,)),
        "model.encoder.layers.0.self_attn.out_proj.weight": _f((64, 64)),
        "model.encoder.layers.0.self_attn.out_proj.bias": _f((64,)),
        "model.encoder.layers.0.final_layer_norm.weight": _f((64,)),
        "model.encoder.layers.0.final_layer_norm.bias": _f((64,)),
        "model.encoder.layers.0.fc1.weight": _f((128, 64)),
        "model.encoder.layers.0.fc1.bias": _f((128,)),
        "model.encoder.layers.0.fc2.weight": _f((64, 128)),
        "model.encoder.layers.0.fc2.bias": _f((64,)),
    }
    _write_safetensors(st_dir / "whisper" / "model.safetensors", wh_t)

    def _vae_res(prefix: str, in_ch: int, out_ch: int) -> dict[str, tuple[str, np.ndarray]]:
        d = {
            f"{prefix}.norm1.gamma": _f((in_ch, 1, 1, 1)),
            f"{prefix}.conv1.weight": _f((out_ch, in_ch, 3, 3, 3)),
            f"{prefix}.conv1.bias": _f((out_ch,)),
            f"{prefix}.norm2.gamma": _f((out_ch, 1, 1, 1)),
            f"{prefix}.conv2.weight": _f((out_ch, out_ch, 3, 3, 3)),
            f"{prefix}.conv2.bias": _f((out_ch,)),
        }
        if in_ch != out_ch:
            d[f"{prefix}.conv_shortcut.weight"] = _f((out_ch, in_ch, 1, 1, 1))
            d[f"{prefix}.conv_shortcut.bias"] = _f((out_ch,))
        return d

    def _vae_attn(prefix: str, ch: int) -> dict[str, tuple[str, np.ndarray]]:
        return {
            f"{prefix}.norm.gamma": _f((ch, 1, 1)),
            f"{prefix}.to_qkv.weight": _f((3 * ch, ch, 1, 1)),
            f"{prefix}.to_qkv.bias": _f((3 * ch,)),
            f"{prefix}.proj.weight": _f((ch, ch, 1, 1)),
            f"{prefix}.proj.bias": _f((ch,)),
        }

    vae_t: dict[str, tuple[str, np.ndarray]] = {
        "encoder.conv_in.weight": _f((8, 3, 3, 3, 3)),
        "encoder.conv_in.bias": _f((8,)),
        "encoder.down_blocks.1.resample.1.weight": _f((8, 8, 3, 3)),
        "encoder.down_blocks.1.resample.1.bias": _f((8,)),
        "encoder.norm_out.gamma": _f((8, 1, 1, 1)),
        "encoder.conv_out.weight": _f((8, 8, 3, 3, 3)),
        "encoder.conv_out.bias": _f((8,)),
        "quant_conv.weight": _f((8, 8, 1, 1, 1)),
        "quant_conv.bias": _f((8,)),
        "post_quant_conv.weight": _f((4, 4, 1, 1, 1)),
        "post_quant_conv.bias": _f((4,)),
        "decoder.conv_in.weight": _f((8, 4, 3, 3, 3)),
        "decoder.conv_in.bias": _f((8,)),
        "decoder.up_blocks.0.upsamplers.0.time_conv.weight": _f((16, 8, 3, 1, 1)),
        "decoder.up_blocks.0.upsamplers.0.time_conv.bias": _f((16,)),
        "decoder.up_blocks.0.upsamplers.0.resample.1.weight": _f((4, 8, 3, 3)),
        "decoder.up_blocks.0.upsamplers.0.resample.1.bias": _f((4,)),
        "decoder.norm_out.gamma": _f((8, 1, 1, 1)),
        "decoder.conv_out.weight": _f((3, 8, 3, 3, 3)),
        "decoder.conv_out.bias": _f((3,)),
    }
    vae_t.update(_vae_res("encoder.down_blocks.0", 8, 8))
    vae_t.update(_vae_res("encoder.down_blocks.2", 8, 8))
    vae_t.update(_vae_res("encoder.mid_block.resnets.0", 8, 8))
    vae_t.update(_vae_attn("encoder.mid_block.attentions.0", 8))
    vae_t.update(_vae_res("encoder.mid_block.resnets.1", 8, 8))
    vae_t.update(_vae_res("decoder.mid_block.resnets.0", 8, 8))
    vae_t.update(_vae_attn("decoder.mid_block.attentions.0", 8))
    vae_t.update(_vae_res("decoder.mid_block.resnets.1", 8, 8))
    vae_t.update(_vae_res("decoder.up_blocks.0.resnets.0", 8, 8))
    vae_t.update(_vae_res("decoder.up_blocks.0.resnets.1", 8, 8))
    vae_t.update(_vae_res("decoder.up_blocks.1.resnets.0", 4, 8))
    vae_t.update(_vae_res("decoder.up_blocks.1.resnets.1", 8, 8))
    _write_safetensors(st_dir / "vae" / "model.safetensors", vae_t)
    dit_t = {
        "x_embedder.proj.weight": _f((32, 4, 1, 2, 2)),
        "x_embedder.proj.bias": _f((32,)),
        "t_embedder.mlp.0.weight": _f((16, 16)),
        "t_embedder.mlp.0.bias": _f((16,)),
        "t_embedder.mlp.2.weight": _f((16, 16)),
        "t_embedder.mlp.2.bias": _f((16,)),
        "y_embedder.y_proj.0.weight": _f((32, 64)),
        "y_embedder.y_proj.0.bias": _f((32,)),
        "y_embedder.y_proj.2.weight": _f((32, 32)),
        "y_embedder.y_proj.2.bias": _f((32,)),
        "audio_proj.proj1.weight": _f((32, 5 * 5 * 64)),
        "audio_proj.proj1.bias": _f((32,)),
        "audio_proj.proj1_vf.weight": _f((32, 8 * 5 * 64)),
        "audio_proj.proj1_vf.bias": _f((32,)),
        "audio_proj.proj2.weight": _f((32, 32)),
        "audio_proj.proj2.bias": _f((32,)),
        "audio_proj.proj3.weight": _f((32, 32)),
        "audio_proj.proj3.bias": _f((32,)),
        "final_layer.adaLN_modulation.1.weight": _f((64, 16)),
        "final_layer.adaLN_modulation.1.bias": _f((64,)),
        "final_layer.linear.weight": _f((16, 32)),
        "final_layer.linear.bias": _f((16,)),
        "blocks.0.adaLN_modulation.1.weight": _f((192, 16)),
        "blocks.0.adaLN_modulation.1.bias": _f((192,)),
        "blocks.0.attn.qkv.weight": _f((96, 32)),
        "blocks.0.attn.qkv.bias": _f((96,)),
        "blocks.0.attn.q_norm.weight": _f((16,)),
        "blocks.0.attn.k_norm.weight": _f((16,)),
        "blocks.0.attn.proj.weight": _f((32, 32)),
        "blocks.0.attn.proj.bias": _f((32,)),
        "blocks.0.pre_crs_attn_norm.weight": _f((32,)),
        "blocks.0.pre_crs_attn_norm.bias": _f((32,)),
        "blocks.0.cross_attn.q_linear.weight": _f((32, 32)),
        "blocks.0.cross_attn.q_linear.bias": _f((32,)),
        "blocks.0.cross_attn.kv_linear.weight": _f((64, 32)),
        "blocks.0.cross_attn.kv_linear.bias": _f((64,)),
        "blocks.0.cross_attn.q_norm.weight": _f((16,)),
        "blocks.0.cross_attn.k_norm.weight": _f((16,)),
        "blocks.0.cross_attn.proj.weight": _f((32, 32)),
        "blocks.0.cross_attn.proj.bias": _f((32,)),
        "blocks.0.audio_adaLN_modulation.1.weight": _f((96, 16)),
        "blocks.0.audio_adaLN_modulation.1.bias": _f((96,)),
        "blocks.0.pre_video_crs_attn_norm.weight": _f((32,)),
        "blocks.0.pre_video_crs_attn_norm.bias": _f((32,)),
        "blocks.0.audio_cross_attn.q_linear.weight": _f((32, 32)),
        "blocks.0.audio_cross_attn.q_linear.bias": _f((32,)),
        "blocks.0.audio_cross_attn.kv_linear.weight": _f((64, 16)),
        "blocks.0.audio_cross_attn.kv_linear.bias": _f((64,)),
        "blocks.0.audio_cross_attn.q_norm.weight": _f((16,)),
        "blocks.0.audio_cross_attn.k_norm.weight": _f((16,)),
        "blocks.0.audio_cross_attn.proj.weight": _f((32, 32)),
        "blocks.0.audio_cross_attn.proj.bias": _f((32,)),
        "blocks.0.ffn.w1.weight": _f((256, 32)),
        "blocks.0.ffn.w2.weight": _f((32, 256)),
        "blocks.0.ffn.w3.weight": _f((256, 32)),
    }
    _write_safetensors(st_dir / "dit" / "model.safetensors", dit_t)

    # Uneven split LoRA block ranks (3 + 5 == 8, not equal 4 + 4) rejected
    kv_pref = lora_key_prefix("blocks.0.cross_attn.kv_linear")
    _write_safetensors(
        st_dir / "lora_a" / "lora.safetensors",
        {
            f"{kv_pref}.lora_down.weight": _f((8, 32)),
            f"{kv_pref}.lora_up.blocks.0.weight": _f((32, 3)),
            f"{kv_pref}.lora_up.blocks.1.weight": _f((32, 5)),
        },
    )
    stores = {
        "umt5": SafetensorsStore(st_dir / "umt5"),
        "whisper": SafetensorsStore(st_dir / "whisper"),
        "vae": SafetensorsStore(st_dir / "vae"),
        "dit": SafetensorsStore(st_dir / "dit"),
        "lora_a": SafetensorsStore(st_dir / "lora_a", single_file="lora.safetensors"),
        "lora_b": SafetensorsStore(st_dir / "lora_b", single_file="lora.safetensors"),
    }
    try:
        with pytest.raises(ValueError, match="equal-chunk"):
            validate_checkpoint_tensors(ck, stores)
    finally:
        for s in stores.values():
            s.close()

    # Unsupported LoRA target (audio_cross_attn) rejected
    aud_pref = lora_key_prefix("blocks.0.audio_cross_attn.q_linear")
    _write_safetensors(
        st_dir / "lora_a" / "lora.safetensors",
        {
            f"{aud_pref}.lora_down.weight": _f((4, 32)),
            f"{aud_pref}.lora_up.weight": _f((32, 4)),
        },
    )
    stores = {
        "umt5": SafetensorsStore(st_dir / "umt5"),
        "whisper": SafetensorsStore(st_dir / "whisper"),
        "vae": SafetensorsStore(st_dir / "vae"),
        "dit": SafetensorsStore(st_dir / "dit"),
        "lora_a": SafetensorsStore(st_dir / "lora_a", single_file="lora.safetensors"),
        "lora_b": SafetensorsStore(st_dir / "lora_b", single_file="lora.safetensors"),
    }
    try:
        with pytest.raises(ValueError, match="unsupported DiT projection"):
            validate_checkpoint_tensors(ck, stores)
    finally:
        for s in stores.values():
            s.close()

    # Orphaned / unexpected LoRA tensor rejected
    w1_pref = lora_key_prefix("blocks.0.ffn.w1")
    _write_safetensors(
        st_dir / "lora_a" / "lora.safetensors",
        {
            f"{w1_pref}.lora_down.weight": _f((4, 32)),
            f"{w1_pref}.lora_up.weight": _f((256, 4)),
            "stray.orphan.weight": _f((4, 4)),
        },
    )
    _write_safetensors(
        st_dir / "lora_b" / "lora.safetensors",
        {
            f"{w1_pref}.lora_down.weight": _f((4, 32)),
            f"{w1_pref}.lora_up.weight": _f((256, 4)),
        },
    )
    stores = {
        "umt5": SafetensorsStore(st_dir / "umt5"),
        "whisper": SafetensorsStore(st_dir / "whisper"),
        "vae": SafetensorsStore(st_dir / "vae"),
        "dit": SafetensorsStore(st_dir / "dit"),
        "lora_a": SafetensorsStore(st_dir / "lora_a", single_file="lora.safetensors"),
        "lora_b": SafetensorsStore(st_dir / "lora_b", single_file="lora.safetensors"),
    }
    try:
        with pytest.raises(ValueError, match="unexpected or orphaned"):
            validate_checkpoint_tensors(ck, stores)
    finally:
        for s in stores.values():
            s.close()

    # Valid full checkpoint passes preflight
    _write_safetensors(
        st_dir / "lora_a" / "lora.safetensors",
        {
            f"{w1_pref}.lora_down.weight": _f((4, 32)),
            f"{w1_pref}.lora_up.weight": _f((256, 4)),
        },
    )
    stores = {
        "umt5": SafetensorsStore(st_dir / "umt5"),
        "whisper": SafetensorsStore(st_dir / "whisper"),
        "vae": SafetensorsStore(st_dir / "vae"),
        "dit": SafetensorsStore(st_dir / "dit"),
        "lora_a": SafetensorsStore(st_dir / "lora_a", single_file="lora.safetensors"),
        "lora_b": SafetensorsStore(st_dir / "lora_b", single_file="lora.safetensors"),
    }
    try:
        validate_checkpoint_tensors(ck, stores)
    finally:
        for s in stores.values():
            s.close()

    # Zero-row split lora_up block rejected at validation time before graph build
    zero_pref = lora_key_prefix("blocks.0.attn.qkv")
    _write_safetensors(
        st_dir / "lora_a" / "lora.safetensors",
        {
            f"{zero_pref}.lora_down.weight": _f((4, 32)),
            f"{zero_pref}.lora_up.blocks.0.weight": ("F32", np.zeros((0, 2), dtype=np.float32)),
            f"{zero_pref}.lora_up.blocks.1.weight": _f((96, 2)),
        },
    )
    stores = {
        "umt5": SafetensorsStore(st_dir / "umt5"),
        "whisper": SafetensorsStore(st_dir / "whisper"),
        "vae": SafetensorsStore(st_dir / "vae"),
        "dit": SafetensorsStore(st_dir / "dit"),
        "lora_a": SafetensorsStore(st_dir / "lora_a", single_file="lora.safetensors"),
        "lora_b": SafetensorsStore(st_dir / "lora_b", single_file="lora.safetensors"),
    }
    try:
        with pytest.raises(ValueError, match="Invalid lora_a tensor"):
            validate_checkpoint_tensors(ck, stores)
    finally:
        for s in stores.values():
            s.close()

    # Non-canonical LoRA prefix with literal dots rejected
    bad_dot_pref = "lora___lorahyphen___blocks.0.ffn.w1"
    _write_safetensors(
        st_dir / "lora_a" / "lora.safetensors",
        {
            f"{bad_dot_pref}.lora_down.weight": _f((4, 32)),
            f"{bad_dot_pref}.lora_up.weight": _f((256, 4)),
        },
    )
    stores = {
        "umt5": SafetensorsStore(st_dir / "umt5"),
        "whisper": SafetensorsStore(st_dir / "whisper"),
        "vae": SafetensorsStore(st_dir / "vae"),
        "dit": SafetensorsStore(st_dir / "dit"),
        "lora_a": SafetensorsStore(st_dir / "lora_a", single_file="lora.safetensors"),
        "lora_b": SafetensorsStore(st_dir / "lora_b", single_file="lora.safetensors"),
    }
    try:
        with pytest.raises(ValueError, match="Non-canonical"):
            validate_checkpoint_tensors(ck, stores)
    finally:
        for s in stores.values():
            s.close()

    # Shard index pointing tensor to wrong shard rejected
    idx_dir = tmp_path / "bad_shard_idx"
    idx_dir.mkdir()
    _write_safetensors(idx_dir / "shard1.safetensors", {"t1": _f((2,))})
    _write_safetensors(idx_dir / "shard2.safetensors", {"t2": _f((2,))})
    (idx_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"t1": "shard2.safetensors", "t2": "shard1.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="declared in shard"):
        SafetensorsStore(idx_dir)

    # UMT5 relative_attention_max_distance <= relative_attention_num_buckets // 4 rejected
    av_umt5, bs_umt5 = _make_minimal_dirs([1.0, 1.0, 1.0, 1.0])
    umt5_cfg_path = bs_umt5 / "text_encoder" / "config.json"
    umt5_cfg_json = json.loads(umt5_cfg_path.read_text(encoding="utf-8"))
    umt5_cfg_json["relative_attention_num_buckets"] = 32
    umt5_cfg_json["relative_attention_max_distance"] = 8
    umt5_cfg_path.write_text(json.dumps(umt5_cfg_json), encoding="utf-8")
    with pytest.raises(ValueError, match="relative-attention bucket geometry"):
        load_and_validate_checkpoint(av_umt5, base_dir=bs_umt5)

    # Conflicting Whisper num_mel_bins vs preprocessor feature_size rejected
    av_mel, bs_mel = _make_minimal_dirs([1.0, 1.0, 1.0, 1.0])
    pp_path = av_mel / "whisper-large-v3" / "preprocessor_config.json"
    pp_j = json.loads(pp_path.read_text(encoding="utf-8"))
    pp_j["feature_size"] = 99
    pp_path.write_text(json.dumps(pp_j), encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees with preprocessor_config feature_size"):
        load_and_validate_checkpoint(av_mel, base_dir=bs_mel)

    # Oversized tokenizer.json (>32 MiB) rejected before reading into bundle
    from families.longcat_video_avatar.checkpoint import (
        _MAX_CONFIG_JSON_BYTES,
        _MAX_SAFETENSORS_INDEX_JSON_BYTES,
        _read_json,
        resolve_tokenizer_json,
    )

    big_tok_dir = tmp_path / "big_tok"
    big_tok_dir.mkdir()
    big_tok = big_tok_dir / "tokenizer.json"
    with big_tok.open("wb") as fh:
        fh.truncate(32 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="32 MiB runtime loader limit"):
        resolve_tokenizer_json(big_tok_dir, vocab_limit=16)

    # Missing tokenizer.json rejected without falling back to unbounded AutoTokenizer
    missing_tok_dir = tmp_path / "missing_tok"
    missing_tok_dir.mkdir()
    with pytest.raises(FileNotFoundError, match=r"Required tokenizer\.json not found"):
        resolve_tokenizer_json(missing_tok_dir, vocab_limit=16)

    # Oversized config JSON (>4 MiB) rejected before parsing
    big_cfg = tmp_path / "big_config.json"
    with big_cfg.open("wb") as fh:
        fh.truncate(_MAX_CONFIG_JSON_BYTES + 1)
    with pytest.raises(ValueError, match="Config JSON .* exceeds .* limit"):
        _read_json(big_cfg)

    # Oversized safetensors index JSON (>32 MiB) rejected before parsing
    big_idx_dir = tmp_path / "big_idx"
    big_idx_dir.mkdir()
    big_idx = big_idx_dir / "model.safetensors.index.json"
    with big_idx.open("wb") as fh:
        fh.truncate(_MAX_SAFETENSORS_INDEX_JSON_BYTES + 1)
    with pytest.raises(ValueError, match="Safetensors index JSON .* exceeds .* limit"):
        SafetensorsStore(big_idx_dir)

    # Behavioral probe: VAE decoder graph must preserve Inf on video_frame (no CLIP/MIN/MAX clamp)
    from families.longcat_video_avatar import vae_builder

    class _ProbeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr
            self.shape = arr.shape

    class _ProbeLayer:
        def __init__(self, out: _ProbeTensor) -> None:
            self._out = out

        def get_output(self, _idx: int) -> _ProbeTensor:
            return self._out

    class _ProbeTrt:
        float32 = "f32"
        bfloat16 = "bf16"

        class ElementWiseOperation:
            MIN = "MIN"
            MAX = "MAX"
            SUM = "SUM"

        class ActivationType:
            CLIP = "CLIP"

        class InterpolationMode:
            NEAREST = "NEAREST"

        class ResizeRoundMode:
            FLOOR = "FLOOR"

        class ResizeCoordinateTransformation:
            ASYMMETRIC = "ASYMMETRIC"

    class _ProbeNet:
        def add_activation(self, x: _ProbeTensor, op) -> _ProbeLayer:
            if op == _ProbeTrt.ActivationType.CLIP:
                return _ProbeLayer(_ProbeTensor(np.clip(x.arr, -1.0, 1.0)))
            return _ProbeLayer(x)

        def add_elementwise(self, a: _ProbeTensor, b: _ProbeTensor, op) -> _ProbeLayer:
            if op == _ProbeTrt.ElementWiseOperation.MIN:
                return _ProbeLayer(_ProbeTensor(np.minimum(a.arr, b.arr)))
            if op == _ProbeTrt.ElementWiseOperation.MAX:
                return _ProbeLayer(_ProbeTensor(np.maximum(a.arr, b.arr)))
            return _ProbeLayer(_ProbeTensor(a.arr + b.arr))

        def add_resize(self, x: _ProbeTensor):
            class _Resize:
                def __init__(self, inp: _ProbeTensor) -> None:
                    self._inp = inp
                    self.shape = inp.shape

                def get_output(self, _idx: int) -> _ProbeTensor:
                    return _ProbeTensor(
                        np.full(self.shape, float(self._inp.arr.flat[0]), dtype=np.float32)
                    )

            return _Resize(x)

    class _ProbeStore:
        def has(self, _name: str) -> bool:
            return False

        def read_f32(self, name: str) -> np.ndarray:
            if "conv_out.weight" in name:
                return np.ones((3, 2, 3, 3, 3), dtype=np.float32)
            if "conv_out.bias" in name:
                return np.zeros((3,), dtype=np.float32)
            if "conv_in.weight" in name:
                return np.ones((2, 2, 3, 3, 3), dtype=np.float32)
            if "conv_in.bias" in name:
                return np.zeros((2,), dtype=np.float32)
            if "post_quant_conv.weight" in name:
                return np.ones((2, 2, 1, 1, 1), dtype=np.float32)
            if "post_quant_conv.bias" in name:
                return np.zeros((2,), dtype=np.float32)
            if "resample.1.weight" in name:
                return np.ones((2, 2, 3, 3), dtype=np.float32)
            if "resample.1.bias" in name:
                return np.zeros((2,), dtype=np.float32)
            if name.endswith(".weight"):
                return np.ones((2, 2, 3, 3, 3), dtype=np.float32)
            if name.endswith(".bias") or name.endswith(".gamma"):
                return np.ones((2,), dtype=np.float32)
            return np.ones((2,), dtype=np.float32)

    recorded_outputs: dict[str, np.ndarray] = {}

    class _ProbeGraph:
        def __init__(self, store, _logger, **_kwargs) -> None:
            self.store = store
            self.trt = _ProbeTrt
            self.net = _ProbeNet()

        def add_input(self, name: str, _dt, shape) -> _ProbeTensor:
            val = float("inf") if name == "latent_frame" else 0.0
            return _ProbeTensor(np.full(shape, val, dtype=np.float32))

        def const_f32(self, arr) -> _ProbeTensor:
            return _ProbeTensor(np.asarray(arr, dtype=np.float32))

        def const(self, arr, _dt) -> _ProbeTensor:
            return _ProbeTensor(np.asarray(arr, dtype=np.float32))

        def cast(self, x: _ProbeTensor, _dt) -> _ProbeTensor:
            return x

        def add(self, a: _ProbeTensor, b: _ProbeTensor) -> _ProbeTensor:
            return _ProbeTensor(a.arr + b.arr)

        def mul(self, a: _ProbeTensor, b: _ProbeTensor) -> _ProbeTensor:
            return _ProbeTensor(a.arr * b.arr)

        def silu(self, x: _ProbeTensor) -> _ProbeTensor:
            return x

        def reshape(self, x: _ProbeTensor, shape) -> _ProbeTensor:
            return _ProbeTensor(np.broadcast_to(x.arr.flat[0], shape).astype(np.float32).copy())

        def transpose(self, x: _ProbeTensor, perm) -> _ProbeTensor:
            return _ProbeTensor(np.transpose(x.arr, perm))

        def concat(self, tensors, axis: int) -> _ProbeTensor:
            return _ProbeTensor(np.concatenate([t.arr for t in tensors], axis=axis))

        def slice(self, x: _ProbeTensor, start, size, _stride=None) -> _ProbeTensor:
            sl = tuple(slice(s, s + n) for s, n in zip(start, size, strict=True))
            return _ProbeTensor(x.arr[sl])

        def conv2d(self, x: _ProbeTensor, w: np.ndarray, _b, **_kw) -> _ProbeTensor:
            shape = (x.shape[0], w.shape[0], x.shape[2], x.shape[3])
            return _ProbeTensor(np.full(shape, float(np.max(x.arr)), dtype=np.float32))

        def conv3d(self, x: _ProbeTensor, w: np.ndarray, _b, **kw) -> _ProbeTensor:
            pad = kw.get("padding", (0, 0, 0))
            t_out = x.shape[2] - w.shape[2] + 1 + 2 * pad[0]
            shape = (x.shape[0], w.shape[0], t_out, x.shape[3], x.shape[4])
            return _ProbeTensor(np.full(shape, float(np.max(x.arr)), dtype=np.float32))

        def mark_output(self, x: _ProbeTensor, name: str, _dt) -> None:
            recorded_outputs[name] = x.arr

        def build_to_stream(self, _stream) -> int:
            return 1

    orig_graph = vae_builder.Graph
    orig_rms = vae_builder._wan_rms_norm_3d
    orig_attn = vae_builder._wan_attention_2d
    vae_builder.Graph = _ProbeGraph
    vae_builder._wan_rms_norm_3d = lambda _g, x, *_a, **_kw: x
    vae_builder._wan_attention_2d = lambda _g, x, *_a, **_kw: x
    try:
        tiny_vae = WanVaeConfig(
            base_dim=2,
            dim_mult=(1, 1),
            num_res_blocks=1,
            temperal_downsample=(False,),
            z_dim=2,
            latents_mean=(0.0, 0.0),
            latents_std=(1.0, 1.0),
            scale_factor_temporal=1,
            scale_factor_spatial=2,
        )
        vae_builder.build_vae_decoder_step(
            tiny_vae,
            _ProbeStore(),
            None,
            height=4,
            width=4,
            first_frame_only=True,
            stream=io.BytesIO(),
        )
    finally:
        vae_builder.Graph = orig_graph
        vae_builder._wan_rms_norm_3d = orig_rms
        vae_builder._wan_attention_2d = orig_attn
    assert "video_frame" in recorded_outputs
    assert np.isinf(recorded_outputs["video_frame"]).all()

    # Odd DiT head_dim rejected
    with pytest.raises(ValueError, match="head_dim"):
        parse_dit_config(
            {
                "in_channels": 4,
                "out_channels": 4,
                "hidden_size": 14,
                "depth": 1,
                "num_heads": 2,
                "caption_channels": 64,
                "adaln_tembed_dim": 16,
                "frequency_embedding_size": 16,
            },
            lora_rank=4,
        )


def test_e2e_conftest_testcase_selection_and_markers(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from families.longcat_video_avatar.tests import conftest as e2e_conftest
    from families.longcat_video_avatar.tests import test_e2e

    marks = {m.name for m in getattr(test_e2e.test_longcat_video_avatar_e2e, "pytestmark", [])}
    assert {"gpu", "trt"} <= marks

    def _cfg(
        models: list[str], cases: list[str], models_file: str | None = None
    ) -> SimpleNamespace:
        def _get(opt: str):
            if opt == "--e2e-model":
                return models
            if opt == "--e2e-testcase":
                return cases
            if opt == "--e2e-models-file":
                return models_file
            return []

        return SimpleNamespace(getoption=_get)

    own_item = SimpleNamespace(
        path=e2e_conftest._E2E_FILE,
        originalname="test_longcat_video_avatar_e2e",
        callspec=SimpleNamespace(
            id="longcat-video-avatar-1.6-480p-ai2v",
            params={"case_name": "longcat-video-avatar-1.6-480p-ai2v"},
        ),
        iter_markers=lambda _name: [],
    )
    sibling_item = SimpleNamespace(
        path=Path("/repo/families/other/tests/test_e2e.py"),
        originalname="test_e2e",
        callspec=SimpleNamespace(id="other-family-case", params={"case": "other-family-case"}),
        iter_markers=lambda _name: [],
    )
    sibling_renamed_param = SimpleNamespace(
        path=Path("/repo/families/other/tests/test_e2e.py"),
        originalname="test_e2e",
        callspec=SimpleNamespace(id="other-scenario-1", params={"scenario": "other-scenario-1"}),
        iter_markers=lambda _name: [],
    )
    unit_item = SimpleNamespace(
        path=e2e_conftest._TEST_ROOT / "test_unit.py",
        originalname="test_some_unit",
        name="test_some_unit",
        callspec=None,
        iter_markers=lambda _name: [],
    )
    sibling_case_name_item = SimpleNamespace(
        path=Path("/repo/families/other/tests/test_e2e.py"),
        originalname="test_other_e2e",
        name="test_other_e2e[other-valid-case]",
        callspec=SimpleNamespace(
            id="other-valid-case",
            params={"case_name": "other-valid-case"},
        ),
        iter_markers=lambda _name: [],
    )
    # Unknown testcase fails with UsageError in LongCat-only invocations (E2E, unit-only, or empty)
    with pytest.raises(pytest.UsageError, match="no-such-case"):
        e2e_conftest.pytest_collection_modifyitems(_cfg([], ["no-such-case"]), [own_item])
    with pytest.raises(pytest.UsageError, match="no-such-case"):
        e2e_conftest.pytest_collection_modifyitems(
            _cfg([], ["no-such-case"]), [own_item, unit_item]
        )
    # Cross-family collection (including non-e2e-named sibling tests such as test_reference_parity)
    # must never be rejected by LongCat's family-local conftest hook.
    sibling_parity_item = SimpleNamespace(
        path=Path("/repo/families/other/tests/test_e2e.py"),
        originalname="test_reference_parity",
        name="test_reference_parity[sibling-case]",
        callspec=SimpleNamespace(id="sibling-case", params={"scenario": "sibling-case"}),
        iter_markers=lambda _name: [],
    )
    e2e_conftest.pytest_collection_modifyitems(
        _cfg([], ["sibling-case"]), [sibling_parity_item, unit_item]
    )
    e2e_conftest.pytest_collection_modifyitems(
        _cfg([], ["other-valid-case"]), [own_item, sibling_case_name_item, unit_item]
    )
    e2e_conftest.pytest_collection_modifyitems(
        _cfg([], ["other-scenario-1"]), [own_item, sibling_renamed_param]
    )
    e2e_conftest.pytest_collection_modifyitems(
        _cfg([], ["other-family-case"]), [own_item, sibling_item]
    )
    # Mixed multi-family --e2e-model selections targeting a sibling testcase must never abort in
    # either test_e2e._selected_cases parametrization or conftest collection validation.
    assert test_e2e._selected_cases(
        _cfg(["longcat_video_avatar", "sibling_family"], ["sibling-case"])
    ) == ([], True)
    e2e_conftest.pytest_collection_modifyitems(
        _cfg(["longcat_video_avatar", "sibling_family"], ["sibling-case"]),
        [sibling_parity_item],
    )
    e2e_conftest.pytest_collection_modifyitems(
        _cfg(["longcat_video_avatar", "sibling_family"], ["sibling-case"]),
        [own_item, sibling_parity_item],
    )
    e2e_conftest.pytest_collection_modifyitems(
        _cfg(["longcat_video_avatar", "sibling_family"], ["sibling-case"]),
        [],
    )
    e2e_conftest.pytest_collection_modifyitems(
        _cfg(["longcat_video_avatar"], ["sibling-case"]),
        [sibling_parity_item],
    )
    # Own collected testcase succeeds
    e2e_conftest.pytest_collection_modifyitems(
        _cfg([], ["longcat-video-avatar-1.6-480p-ai2v"]), [own_item]
    )
    # --e2e-models-file bypasses unknown-testcase check just like --e2e-model
    mf = tmp_path / "models.txt"
    mf.write_text("some-other-model\n", encoding="utf-8")
    e2e_conftest.pytest_collection_modifyitems(
        _cfg([], ["no-such-case"], models_file=str(mf)), [own_item]
    )
    # Host-only invocation (no test_e2e.py collected) still rejects unmatched own model + testcase
    with pytest.raises(pytest.UsageError, match="matches no testcase"):
        e2e_conftest.pytest_collection_modifyitems(
            _cfg(["longcat_video_avatar"], ["no-such-case"]), []
        )
    # Host-only LongCat invocation (only test_unit.py collected) and deselected runs (empty items)
    # reject testcase-only typos against LongCat's manifest while allowing valid own cases.
    with pytest.raises(pytest.UsageError, match="no-such-case"):
        e2e_conftest.pytest_collection_modifyitems(_cfg([], ["no-such-case"]), [unit_item])
    e2e_conftest.pytest_collection_modifyitems(
        _cfg([], ["longcat-video-avatar-1.6-480p-ai2v"]), [unit_item]
    )
    with pytest.raises(pytest.UsageError, match="no-such-case"):
        e2e_conftest.pytest_collection_modifyitems(_cfg([], ["no-such-case"]), [])
    e2e_conftest.pytest_collection_modifyitems(_cfg([], ["longcat-video-avatar-1.6-480p-ai2v"]), [])
    # Explicit testcase typos are rejected even when a LongCat model filter is also set
    with pytest.raises(pytest.UsageError, match="typo"):
        e2e_conftest.pytest_collection_modifyitems(
            _cfg(["longcat_video_avatar"], ["longcat-video-avatar-1.6-480p-ai2v,typo"]), [own_item]
        )
    # Pure-Pillow animated WebP fallback works without system ffmpeg or when ffmpeg lacks libx264
    import shutil
    import subprocess
    from PIL import Image

    orig_which = shutil.which
    orig_run = subprocess.run
    try:
        shutil.which = lambda _name: None  # type: ignore[assignment]
        frames = np.zeros((3, 16, 16, 3), dtype=np.uint8)
        frames[1, :, :, 0] = 128
        frames[2, :, :, 1] = 255
        preview = test_e2e._write_video_preview(frames, 25.0, tmp_path, "sample_preview")
        assert preview.suffix == ".webp" and preview.is_file()
        with Image.open(preview) as im:
            assert im.format == "WEBP" and getattr(im, "n_frames", 1) == 3

        # Installed ffmpeg missing libx264 falls back cleanly to animated WebP
        shutil.which = lambda _name: "/usr/bin/ffmpeg"  # type: ignore[assignment]
        subprocess.run = lambda *_a, **_kw: SimpleNamespace(  # type: ignore[assignment]
            returncode=1, stderr=b"Unknown encoder 'libx264'\n"
        )
        fb_preview = test_e2e._write_video_preview(frames, 25.0, tmp_path, "fallback_preview")
        assert fb_preview.suffix == ".webp" and fb_preview.is_file()
        assert not (tmp_path / "fallback_preview.mp4").exists()
    finally:
        shutil.which = orig_which
        subprocess.run = orig_run


def test_tokenizer_post_processor_and_whisper_activation_validation(tmp_path: Path) -> None:
    from families.longcat_video_avatar.checkpoint import (
        load_and_validate_checkpoint,
        validate_bf16_distill_schedule,
        validate_tokenizer_json,
    )

    base_tok = {
        "normalizer": {"type": "NFKC"},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
        "model": {
            "type": "Unigram",
            "unk_id": 2,
            "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]],
        },
    }
    valid_tok = {
        **base_tok,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {"</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}},
        },
    }
    validate_tokenizer_json(json.dumps(valid_tok).encode(), vocab_limit=3, eos_id=1, pad_id=0)

    bad_pp = {
        **base_tok,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {"</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}},
        },
    }
    with pytest.raises(ValueError, match="post_processor"):
        validate_tokenizer_json(json.dumps(bad_pp).encode(), vocab_limit=3, eos_id=1, pad_id=0)

    bad_eos = {
        **base_tok,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {"</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]}},
        },
    }
    with pytest.raises(ValueError, match="post_processor EOS mapping"):
        validate_tokenizer_json(json.dumps(bad_eos).encode(), vocab_limit=3, eos_id=1, pad_id=0)

    null_pp = {**base_tok, "post_processor": None}
    with pytest.raises(ValueError, match="post_processor"):
        validate_tokenizer_json(json.dumps(null_pp).encode(), vocab_limit=3, eos_id=1, pad_id=0)

    dual_op = {
        **base_tok,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}, "SpecialToken": {"id": "</s>"}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {"</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}},
        },
    }
    with pytest.raises(ValueError, match="post_processor"):
        validate_tokenizer_json(json.dumps(dual_op).encode(), vocab_limit=3, eos_id=1, pad_id=0)

    for bad_id in (True, 1.0):
        bad_eos_type = {
            **base_tok,
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "</s>", "type_id": 0}},
                ],
                "special_tokens": {"</s>": {"id": "</s>", "ids": [bad_id], "tokens": ["</s>"]}},
            },
        }
        with pytest.raises(ValueError, match="post_processor EOS mapping"):
            validate_tokenizer_json(
                json.dumps(bad_eos_type).encode(), vocab_limit=3, eos_id=1, pad_id=0
            )

    # Build-time BF16 schedule preflight rejects shift=100.0 with 8 steps
    with pytest.raises(ValueError, match="BF16 timesteps"):
        validate_bf16_distill_schedule(8, num_train_timesteps=1000, shift=100.0)

    # Whisper checkpoint with non-GELU activation_function rejected at config parse time
    av = tmp_path / "av_bad_act"
    bs = tmp_path / "bs_bad_act"
    for d in (
        av / "base_model",
        av / "whisper-large-v3",
        av / "scheduler",
        av / "loraA",
        av / "loraB",
        bs / "tokenizer",
        bs / "text_encoder",
        bs / "vae",
    ):
        d.mkdir(parents=True, exist_ok=True)
    (av / "base_model" / "config.json").write_text(
        json.dumps(
            {
                "in_channels": 4,
                "out_channels": 4,
                "hidden_size": 32,
                "depth": 1,
                "num_heads": 2,
                "caption_channels": 16,
                "patch_size": [1, 2, 2],
                "adaln_tembed_dim": 16,
                "frequency_embedding_size": 16,
                "mlp_ratio": 2,
                "text_tokens_zero_pad": True,
                "audio_dim": 16,
                "audio_window": 5,
                "audio_blocks": 5,
                "audio_context_tokens": 2,
            }
        ),
        encoding="utf-8",
    )
    (av / "whisper-large-v3" / "config.json").write_text(
        json.dumps(
            {
                "d_model": 16,
                "encoder_layers": 4,
                "encoder_attention_heads": 2,
                "encoder_ffn_dim": 32,
                "num_mel_bins": 8,
                "max_source_positions": 1500,
                "activation_function": "relu",
            }
        ),
        encoding="utf-8",
    )
    (av / "whisper-large-v3" / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "feature_size": 8,
                "sampling_rate": 16000,
                "n_fft": 400,
                "hop_length": 160,
                "chunk_length": 30,
            }
        ),
        encoding="utf-8",
    )
    (av / "scheduler" / "scheduler_config.json").write_text(
        json.dumps({"num_train_timesteps": 1000, "shift": 12.0}),
        encoding="utf-8",
    )
    (bs / "text_encoder" / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": 8,
                "d_model": 16,
                "d_kv": 8,
                "d_ff": 32,
                "num_layers": 1,
                "num_heads": 2,
                "relative_attention_num_buckets": 4,
                "relative_attention_max_distance": 16,
                "layer_norm_epsilon": 1e-6,
                "eos_token_id": 1,
                "pad_token_id": 0,
                "feed_forward_proj": "gated-gelu",
            }
        ),
        encoding="utf-8",
    )
    (bs / "vae" / "config.json").write_text(
        json.dumps(
            {
                "z_dim": 4,
                "base_dim": 8,
                "dim_mult": [1, 1],
                "num_res_blocks": 1,
                "temperal_downsample": [True],
                "latents_mean": [0.0] * 4,
                "latents_std": [1.0] * 4,
            }
        ),
        encoding="utf-8",
    )
    (bs / "tokenizer" / "tokenizer.json").write_text(json.dumps(valid_tok), encoding="utf-8")
    (bs / "text_encoder" / "model.safetensors").write_bytes(b"")
    (bs / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"")
    _write_safetensors(
        av / "loraA" / "lora.safetensors",
        {"blocks.0.attn.qkv.lora_down.weight": ("F32", np.zeros((2, 32), dtype=np.float32))},
    )
    _write_safetensors(
        av / "loraB" / "lora.safetensors",
        {"blocks.0.attn.qkv.lora_down.weight": ("F32", np.zeros((2, 32), dtype=np.float32))},
    )
    with pytest.raises(ValueError, match="Unsupported Whisper activation_function"):
        load_and_validate_checkpoint(av, base_dir=bs)

    # Fix Whisper activation, then verify UMT5 feed_forward_proj rejects explicit null and
    # 'gated-relu' while accepting omitted key (Transformers default 'gated-gelu').
    (av / "whisper-large-v3" / "config.json").write_text(
        json.dumps(
            {
                "d_model": 16,
                "encoder_layers": 4,
                "encoder_attention_heads": 2,
                "encoder_ffn_dim": 32,
                "num_mel_bins": 8,
                "max_source_positions": 1500,
                "activation_function": "gelu",
            }
        ),
        encoding="utf-8",
    )
    umt5_cfg_base = json.loads((bs / "text_encoder" / "config.json").read_text(encoding="utf-8"))
    for bad_ff in (None, "gated-relu"):
        cfg_copy = dict(umt5_cfg_base)
        cfg_copy["feed_forward_proj"] = bad_ff
        (bs / "text_encoder" / "config.json").write_text(json.dumps(cfg_copy), encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported UMT5 feed_forward_proj"):
            load_and_validate_checkpoint(av, base_dir=bs)

    # Omitted feed_forward_proj defaults to 'gated-gelu' (passes UMT5 check, proceeds to scheduler)
    omitted_cfg = dict(umt5_cfg_base)
    omitted_cfg.pop("feed_forward_proj", None)
    (bs / "text_encoder" / "config.json").write_text(json.dumps(omitted_cfg), encoding="utf-8")
    (av / "scheduler" / "scheduler_config.json").write_text(
        json.dumps({"num_train_timesteps": 1000, "shift": 100.0}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="BF16 timesteps"):
        load_and_validate_checkpoint(av, base_dir=bs)


def test_video_motion_metrics_detect_static_and_reversed_mouth_motion() -> None:
    from families.longcat_video_avatar.tests.test_e2e import (
        _build_video_reference_checks,
        _enforce_video_reference_checks,
        _video_metrics,
        _video_motion_metrics,
    )

    manifest = json.loads(
        (
            Path(__file__).resolve().parent / "manifests" / "longcat-video-avatar-1.6-480p.json"
        ).read_text(encoding="utf-8")
    )
    case = manifest["testcases"][0]

    # Mostly static background (64x64) with localized 8x8 "mouth" motion across 10 frames.
    ref = np.full((10, 64, 64, 3), 120, dtype=np.uint8)
    for t in range(10):
        ref[t, 28:36, 28:36, :] = np.uint8(60 + t * 18)

    # Static output keeps high full-frame cosine (>0.99) but fails the real manifest E2E gate.
    static = np.repeat(ref[:1], 10, axis=0)
    _, _, full_cos_static = _video_metrics(static, ref)
    m_cos_static, dt_cos_static, rel_l2_static = _video_motion_metrics(static, ref)
    assert full_cos_static > 0.99
    assert m_cos_static == 0.0
    assert dt_cos_static == 0.0
    assert rel_l2_static == pytest.approx(1.0)
    with pytest.raises(AssertionError, match="Motion-from-frame0"):
        _enforce_video_reference_checks(_build_video_reference_checks(static, ref, case))

    # Attenuated mouth motion (1/18 amplitude) keeps cosine=1.0 but fails manifest rel_l2 <= 0.90.
    attenuated = ref.copy()
    for t in range(10):
        attenuated[t, 28:36, 28:36, :] = np.uint8(60 + t)
    m_cos_att, dt_cos_att, rel_l2_att = _video_motion_metrics(attenuated, ref)
    assert m_cos_att > 0.99
    assert dt_cos_att > 0.99
    assert rel_l2_att > float(case["video_motion_relative_l2_max"])
    with pytest.raises(AssertionError, match="relative L2"):
        _enforce_video_reference_checks(_build_video_reference_checks(attenuated, ref, case))

    # Opposite-phase mouth motion keeps high full-frame cosine but fails the real manifest E2E gate.
    wrong = ref.copy()
    for t in range(10):
        wrong[t, 28:36, 28:36, :] = np.uint8(222 - t * 18)
    _, _, full_cos_wrong = _video_metrics(wrong, ref)
    m_cos_wrong, dt_cos_wrong, rel_l2_wrong = _video_motion_metrics(wrong, ref)
    assert full_cos_wrong > 0.99
    assert m_cos_wrong < 0.0
    assert dt_cos_wrong < 0.0
    assert rel_l2_wrong > 1.5
    checks_wrong = _build_video_reference_checks(wrong, ref, case)
    by_name = {c["name"]: c["passed"] for c in checks_wrong}
    assert by_name["video_motion_cosine_similarity"] is False
    assert by_name["video_temporal_delta_cosine_similarity"] is False
    assert by_name["video_motion_relative_l2"] is False
    with pytest.raises(AssertionError):
        _enforce_video_reference_checks(checks_wrong)

    # Slightly noisy healthy output passes ALL real manifest E2E checks.
    healthy = np.clip(ref.astype(np.int16) + 1, 0, 255).astype(np.uint8)
    _enforce_video_reference_checks(_build_video_reference_checks(healthy, ref, case))


def test_whisper_loader_ignores_alternate_fp32_and_pickle_files(tmp_path: Path) -> None:
    """Whisper loader must select model.safetensors even when fp32/bin variants coexist."""
    from families.longcat_video_avatar.checkpoint import (
        AVATAR_BF16_ALLOW_PATTERNS,
        open_whisper_store,
    )

    assert "whisper-large-v3/*" not in AVATAR_BF16_ALLOW_PATTERNS
    assert "whisper-large-v3/model.safetensors" in AVATAR_BF16_ALLOW_PATTERNS
    assert "whisper-large-v3/config.json" in AVATAR_BF16_ALLOW_PATTERNS
    assert "whisper-large-v3/preprocessor_config.json" in AVATAR_BF16_ALLOW_PATTERNS

    wh_dir = tmp_path / "whisper-large-v3"
    wh_dir.mkdir()
    _write_safetensors(
        wh_dir / "model.safetensors",
        {"model.encoder.conv1.weight": ("F16", np.ones((2, 2), dtype=np.float16))},
    )
    # Coexisting alternate fp32 shard with duplicate tensor name and pickle .bin file
    _write_safetensors(
        wh_dir / "model.fp32-00001-of-00002.safetensors",
        {"model.encoder.conv1.weight": ("F32", np.full((2, 2), 9.0, dtype=np.float32))},
    )
    (wh_dir / "pytorch_model.bin").write_bytes(b"not-a-safetensors-file")

    with open_whisper_store(wh_dir) as store:
        arr = store.read_f32("model.encoder.conv1.weight")
        assert np.allclose(arr, 1.0)


def test_partial_companion_cache_triggers_online_refresh_and_pinned_e2e_ignores_local_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub
    from families.longcat_video_avatar import checkpoint

    partial = tmp_path / "partial_cache"
    (partial / "tokenizer").mkdir(parents=True)
    (partial / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")

    complete = tmp_path / "complete_cache"
    for rel in (
        "tokenizer/tokenizer.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    ):
        p = complete / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")

    calls: list[tuple[bool, str | None, str | None]] = []

    def fake_snapshot_download(**kwargs):
        local_only = bool(kwargs.get("local_files_only", False))
        calls.append((local_only, kwargs.get("repo_id"), kwargs.get("revision")))
        return str(partial if local_only else complete)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    # Online default (local_files_only=None): incomplete local cache triggers online refresh!
    avatar_dir = tmp_path / "avatar"
    avatar_dir.mkdir()
    resolved = checkpoint.resolve_base_video_dir(avatar_dir, local_files_only=None)
    assert resolved == complete
    assert calls == [
        (True, checkpoint.BASE_LONGCAT_VIDEO_REPO, checkpoint.BASE_LONGCAT_VIDEO_REVISION),
        (False, checkpoint.BASE_LONGCAT_VIDEO_REPO, checkpoint.BASE_LONGCAT_VIDEO_REVISION),
    ]

    # Strict offline (local_files_only=True): never triggers online download, raises FileNotFoundError.
    calls.clear()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        checkpoint.resolve_base_video_dir(avatar_dir, local_files_only=True)
    assert calls == [
        (True, checkpoint.BASE_LONGCAT_VIDEO_REPO, checkpoint.BASE_LONGCAT_VIDEO_REVISION)
    ]

    # allow_local_fallback=False ignores adjacent ../LongCat-Video and resolves pinned snapshot!
    sibling_base = tmp_path / "LongCat-Video"
    for rel in (
        "tokenizer/tokenizer.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    ):
        p = sibling_base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")
    calls.clear()
    resolved_pinned = checkpoint.resolve_base_video_dir(
        avatar_dir, local_files_only=None, allow_local_fallback=False
    )
    assert resolved_pinned == complete
    assert calls == [
        (True, checkpoint.BASE_LONGCAT_VIDEO_REPO, checkpoint.BASE_LONGCAT_VIDEO_REVISION),
        (False, checkpoint.BASE_LONGCAT_VIDEO_REPO, checkpoint.BASE_LONGCAT_VIDEO_REVISION),
    ]

    # Exercise E2E _resolve_checkpoint and assert exact pinned companion repo_id & revision
    from families.longcat_video_avatar.tests import test_e2e

    calls.clear()
    manifest_path = (
        Path(__file__).resolve().parent / "manifests" / "longcat-video-avatar-1.6-480p.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    monkeypatch.setattr(test_e2e, "resolve_hf_snapshot", lambda *_a, **_kw: avatar_dir)
    got_av, got_base, meta = test_e2e._resolve_checkpoint(manifest)
    assert got_av == avatar_dir and got_base == complete
    assert meta["base_hf_id"] == checkpoint.BASE_LONGCAT_VIDEO_REPO
    assert meta["base_hf_revision"] == checkpoint.BASE_LONGCAT_VIDEO_REVISION
    assert calls == [
        (True, checkpoint.BASE_LONGCAT_VIDEO_REPO, checkpoint.BASE_LONGCAT_VIDEO_REVISION),
        (False, checkpoint.BASE_LONGCAT_VIDEO_REPO, checkpoint.BASE_LONGCAT_VIDEO_REVISION),
    ]


def test_sdk_runtime_preserves_native_build_dir_when_trtmc_is_in_build_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from families.longcat_video_avatar.tests import test_e2e

    cli_dir = tmp_path / "cli_build"
    native_dir = tmp_path / "native_build"
    cli_dir.mkdir()
    native_dir.mkdir()
    trtmc_bin = cli_dir / "trtmc"
    trtmc_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    trtmc_bin.chmod(0o755)
    (native_dir / "libtrtmc_model_longcat_video_avatar.so").write_bytes(b"ELF")

    monkeypatch.setenv("TRTMC_BUILD_DIR", str(cli_dir))
    monkeypatch.setenv("TRTMC_NATIVE_BUILD_DIR", str(native_dir))
    monkeypatch.delenv("TRTMC_BINARY", raising=False)
    monkeypatch.delenv("TRTMC_RUNTIME_ROOT", raising=False)
    cli, runtime_root, native_build = test_e2e._runtime()
    assert cli == trtmc_bin.resolve() and cli.is_absolute()
    assert runtime_root == native_dir.resolve() and runtime_root.is_absolute()
    assert native_build == native_dir.resolve() and native_build.is_absolute()

    # Relative TRTMC_BUILD_DIR="." resolves to absolute paths rather than bare "trtmc"
    monkeypatch.chdir(cli_dir)
    monkeypatch.setenv("TRTMC_BUILD_DIR", ".")
    monkeypatch.setenv("TRTMC_NATIVE_BUILD_DIR", ".")
    rel_cli, rel_rt, rel_native = test_e2e._runtime()
    assert rel_cli == trtmc_bin.resolve() and rel_cli.is_absolute()
    assert rel_rt == cli_dir.resolve() and rel_native == cli_dir.resolve()

    # Bare TRTMC_BINARY="trtmc" preserves PATH lookup even when ./trtmc exists in CWD,
    # whereas explicit "./missing_trtmc" resolves to an absolute path and never falls back to PATH.
    monkeypatch.setenv("TRTMC_BINARY", "trtmc")
    bare_cli, _, _ = test_e2e._runtime()
    assert bare_cli == Path("trtmc") and not bare_cli.is_absolute()
    monkeypatch.setenv("TRTMC_BINARY", "./missing_trtmc")
    explicit_cli, _, _ = test_e2e._runtime()
    assert explicit_cli == (cli_dir / "missing_trtmc").resolve() and explicit_cli.is_absolute()


def test_strict_json_dit_zero_pad_and_whisper_rate_ratio(tmp_path: Path) -> None:
    from families.longcat_video_avatar.checkpoint import (
        load_and_validate_checkpoint,
        parse_dit_config,
        validate_tokenizer_json,
    )

    with pytest.raises(ValueError, match="(?i)non-standard JSON constant"):
        validate_tokenizer_json(
            b'{"model":{"type":"Unigram","unk_id":0,"vocab":[["<pad>",NaN]]}}',
            vocab_limit=1,
            eos_id=0,
            pad_id=0,
        )

    with pytest.raises(ValueError, match="text_tokens_zero_pad"):
        parse_dit_config(
            {
                "in_channels": 4,
                "out_channels": 4,
                "hidden_size": 16,
                "depth": 1,
                "num_heads": 2,
                "caption_channels": 16,
                "adaln_tembed_dim": 16,
                "frequency_embedding_size": 16,
                "text_tokens_zero_pad": False,
            },
            lora_rank=4,
        )

    # Whisper hop_length=80, chunk_length=15 satisfies chunk*sr == 2*1500*hop,
    # but produces 100 pos/s != 2 * 25 fps -> must be rejected at checkpoint load!
    av = tmp_path / "av_rate"
    bs = tmp_path / "bs_rate"
    for d in (
        av / "base_model",
        av / "whisper-large-v3",
        av / "scheduler",
        av / "loraA",
        av / "loraB",
        bs / "tokenizer",
        bs / "text_encoder",
        bs / "vae",
    ):
        d.mkdir(parents=True, exist_ok=True)
    (av / "base_model" / "config.json").write_text(
        json.dumps(
            {
                "in_channels": 4,
                "out_channels": 4,
                "hidden_size": 32,
                "depth": 1,
                "num_heads": 2,
                "caption_channels": 16,
                "patch_size": [1, 2, 2],
                "adaln_tembed_dim": 16,
                "frequency_embedding_size": 16,
                "mlp_ratio": 2,
                "text_tokens_zero_pad": True,
                "audio_dim": 16,
                "audio_window": 5,
                "audio_blocks": 5,
                "audio_context_tokens": 2,
            }
        ),
        encoding="utf-8",
    )
    (av / "whisper-large-v3" / "config.json").write_text(
        json.dumps(
            {
                "d_model": 16,
                "encoder_layers": 4,
                "encoder_attention_heads": 2,
                "encoder_ffn_dim": 32,
                "num_mel_bins": 8,
                "max_source_positions": 1500,
                "activation_function": "gelu",
            }
        ),
        encoding="utf-8",
    )
    (av / "whisper-large-v3" / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "feature_size": 8,
                "sampling_rate": 16000,
                "n_fft": 400,
                "hop_length": 80,
                "chunk_length": 15,
            }
        ),
        encoding="utf-8",
    )
    (av / "scheduler" / "scheduler_config.json").write_text(
        json.dumps({"num_train_timesteps": 1000, "shift": 7.0}),
        encoding="utf-8",
    )
    (bs / "text_encoder" / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": 8,
                "d_model": 16,
                "d_kv": 8,
                "d_ff": 32,
                "num_layers": 1,
                "num_heads": 2,
                "relative_attention_num_buckets": 4,
                "relative_attention_max_distance": 16,
                "layer_norm_epsilon": 1e-6,
                "eos_token_id": 1,
                "pad_token_id": 0,
            }
        ),
        encoding="utf-8",
    )
    (bs / "vae" / "config.json").write_text(
        json.dumps(
            {
                "z_dim": 4,
                "base_dim": 8,
                "dim_mult": [1, 1],
                "num_res_blocks": 1,
                "temperal_downsample": [True],
                "latents_mean": [0.0] * 4,
                "latents_std": [1.0] * 4,
            }
        ),
        encoding="utf-8",
    )
    (bs / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
    (bs / "text_encoder" / "model.safetensors").write_bytes(b"")
    (bs / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"")
    _write_safetensors(
        av / "loraA" / "lora.safetensors",
        {"blocks.0.attn.qkv.lora_down.weight": ("F32", np.zeros((2, 32), dtype=np.float32))},
    )
    _write_safetensors(
        av / "loraB" / "lora.safetensors",
        {"blocks.0.attn.qkv.lora_down.weight": ("F32", np.zeros((2, 32), dtype=np.float32))},
    )
    with pytest.raises(ValueError, match="Whisper encoder rate mismatch"):
        load_and_validate_checkpoint(av, base_dir=bs)


def test_trt_graph_none_workspace_and_model_build_resource_cleanup_and_section_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from families.longcat_video_avatar import graph as trt_graph
    from families.longcat_video_avatar import model as lva_model
    from families.longcat_video_avatar.checkpoint import parse_dit_config

    # Graph(workspace_bytes=None).build_to_stream must not crash with TypeError
    class _FakeMemPool:
        WORKSPACE = "WORKSPACE"

    class _FakeStreamWriter:
        pass

    class _FakeConfig:
        def __init__(self) -> None:
            self.limits: list[tuple] = []
            self.cleared: list = []
            self.builder_optimization_level = 0

        def clear_flag(self, f) -> None:
            self.cleared.append(f)

        def set_memory_pool_limit(self, pool, n: int) -> None:
            self.limits.append((pool, n))

    class _FakeBuilder:
        def __init__(self) -> None:
            self.cfg = _FakeConfig()

        def create_network(self, _flags):
            return SimpleNamespace()

        def create_builder_config(self):
            return self.cfg

        def build_serialized_network_to_stream(self, _net, _cfg, writer):
            writer.write(b"PLAN")
            return True

    fake_trt = SimpleNamespace(
        NetworkDefinitionCreationFlag=SimpleNamespace(STRONGLY_TYPED=1),
        BuilderFlag=SimpleNamespace(TF32=2),
        MemoryPoolType=_FakeMemPool,
        IStreamWriter=_FakeStreamWriter,
        Builder=lambda _logger: _FakeBuilder(),
    )
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    g = trt_graph.Graph(store=None, logger=None, workspace_bytes=None)
    buf = io.BytesIO()
    assert g.build_to_stream(buf) == 4
    assert buf.getvalue() == b"PLAN"
    assert g.builder.cfg.limits == []

    # model.build must close all opened checkpoint stores on early validation error AND reject >64 sections
    closed: list[str] = []

    class _DummyStore:
        def __init__(self, tag: str) -> None:
            self._tag = tag

        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> None:
            closed.append(self._tag)

    def _make_fake_ckpt(dit_depth: int):
        dit = parse_dit_config(
            {
                "in_channels": 4,
                "out_channels": 4,
                "hidden_size": 16,
                "depth": dit_depth,
                "num_heads": 2,
                "caption_channels": 16,
                "patch_size": [1, 2, 2],
                "adaln_tembed_dim": 16,
                "frequency_embedding_size": 16,
                "text_tokens_zero_pad": True,
                "audio_dim": 16,
                "audio_window": 5,
                "audio_blocks": 5,
                "audio_context_tokens": 2,
            },
            lora_rank=4,
        )
        vae = WanVaeConfig(
            base_dim=8,
            dim_mult=(1, 1),
            num_res_blocks=1,
            temperal_downsample=(True,),
            z_dim=4,
            latents_mean=(0.0,) * 4,
            latents_std=(1.0,) * 4,
            scale_factor_temporal=4,
            scale_factor_spatial=8,
        )
        ckpt = SimpleNamespace(
            dit=dit,
            vae=vae,
            umt5=SimpleNamespace(vocab_size=8, d_model=16, num_layers=1),
            whisper=SimpleNamespace(d_model=16, encoder_layers=4, num_mel_bins=8),
            scheduler=SimpleNamespace(num_train_timesteps=1000, shift=7.0),
        )
        stores = {k: _DummyStore(k) for k in ("dit", "loraA", "loraB", "whisper", "umt5", "vae")}
        return ckpt, stores, b"{}"

    def _make_req(height: int, width: int) -> SimpleNamespace:
        return SimpleNamespace(
            backend="trt",
            task="audio_image_text_to_video",
            precision="bf16",
            quantization=None,
            tensor_parallel_size=1,
            context_parallel_size=1,
            max_batch_size=1,
            dynamic_kv_cache=False,
            fp32_layers=None,
            mtp_seq_len=None,
            graph_transform=None,
            image_height=height,
            image_width=width,
            video_num_frames=9,
            max_sequence_length=32,
            model_dir=str(tmp_path),
        )

    monkeypatch.setattr(
        lva_model, "load_and_validate_checkpoint", lambda *a, **kw: _make_fake_ckpt(1)
    )
    with pytest.raises(ValueError, match="multiple"):
        lva_model.build(_make_req(481, 832), None)
    assert set(closed) == {"dit", "loraA", "loraB", "whisper", "umt5", "vae"}

    closed.clear()
    monkeypatch.setattr(
        lva_model, "load_and_validate_checkpoint", lambda *a, **kw: _make_fake_ckpt(424)
    )
    with pytest.raises(ValueError, match="limit of 64 sections"):
        lva_model.build(_make_req(480, 832), None)
    assert set(closed) == {"dit", "loraA", "loraB", "whisper", "umt5", "vae"}


def test_streamed_umt5_embedding_table_handles_multi_block_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from families.longcat_video_avatar.checkpoint import SafetensorsStore
    from families.longcat_video_avatar.text_builder import write_umt5_embedding_table

    # 5000 rows > 4096 block size exercises multiple streamed row blocks without whole-table reads
    rng = np.random.default_rng(7)
    emb = rng.standard_normal((5000, 8)).astype(np.float32)
    st_dir = tmp_path / "umt5_multi_block"
    st_dir.mkdir()
    _write_safetensors(st_dir / "model.safetensors", {"shared.weight": ("F32", emb)})

    buf = io.BytesIO()
    with SafetensorsStore(st_dir) as store:
        monkeypatch.setattr(
            store,
            "read_bf16_u16",
            lambda _name: pytest.fail("whole-table read_bf16_u16 must not be called"),
        )
        monkeypatch.setattr(
            store,
            "read_f32",
            lambda _name: pytest.fail("whole-table read_f32 must not be called"),
        )
        nbytes = write_umt5_embedding_table(store, buf)
    expected = f32_to_bf16_u16(emb).tobytes()
    assert nbytes == len(expected)
    assert buf.getvalue() == expected


def test_snapshot_validation_and_graph_helper_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    import huggingface_hub

    from families.longcat_video_avatar import checkpoint
    from families.longcat_video_avatar import graph as trt_graph

    # 1. Avatar snapshot resolver checks required files + indexed shards, completing online or failing offline
    partial_avatar = tmp_path / "avatar_partial"
    complete_avatar = tmp_path / "avatar_complete"
    idx_json = json.dumps({"weight_map": {"w0": "s0.safetensors", "w1": "s1.safetensors"}})
    for root, include_s1 in ((partial_avatar, False), (complete_avatar, True)):
        for rel, body in (
            ("base_model/config.json", "{}"),
            ("base_model/diffusion_pytorch_model.safetensors.index.json", idx_json),
            ("base_model/s0.safetensors", ""),
            ("loraA/lora.safetensors", ""),
            ("loraB/lora.safetensors", ""),
            ("scheduler/scheduler_config.json", "{}"),
            ("whisper-large-v3/config.json", "{}"),
            ("whisper-large-v3/preprocessor_config.json", "{}"),
            ("whisper-large-v3/model.safetensors", ""),
        ):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
        if include_s1:
            (root / "base_model" / "s1.safetensors").write_text("", encoding="utf-8")

    dl_calls: list[bool] = []

    def _fake_dl(**kwargs):
        lo = bool(kwargs.get("local_files_only", False))
        dl_calls.append(lo)
        return str(partial_avatar if lo else complete_avatar)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_dl)
    got = checkpoint.resolve_hf_snapshot(
        "meituan-longcat/LongCat-Video-Avatar-1.6",
        "0" * 40,
        allow_patterns=checkpoint.AVATAR_BF16_ALLOW_PATTERNS,
        local_files_only=None,
    )
    assert got == complete_avatar
    assert dl_calls == [True, False]

    dl_calls.clear()
    with pytest.raises(FileNotFoundError, match=r"base_model/s1\.safetensors"):
        checkpoint.resolve_hf_snapshot(
            "meituan-longcat/LongCat-Video-Avatar-1.6",
            "0" * 40,
            allow_patterns=checkpoint.AVATAR_BF16_ALLOW_PATTERNS,
            local_files_only=True,
        )
    assert dl_calls == [True]

    # 2. Metaspace split must be boolean when present; omission is valid
    base_tok = {
        "normalizer": {"type": "NFKC"},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
        "model": {
            "type": "Unigram",
            "unk_id": 2,
            "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]],
        },
    }
    checkpoint.validate_tokenizer_json(
        json.dumps(base_tok).encode("utf-8"), vocab_limit=3, eos_id=1, pad_id=0
    )
    for bad_split in (None, "false", 0):
        bad_tok = json.loads(json.dumps(base_tok))
        bad_tok["pre_tokenizer"]["split"] = bad_split
        with pytest.raises(ValueError, match="split"):
            checkpoint.validate_tokenizer_json(
                json.dumps(bad_tok).encode("utf-8"), vocab_limit=3, eos_id=1, pad_id=0
            )

    # 3. Scheduler config with use_dynamic_shifting=true is rejected before compilation
    av = tmp_path / "dyn_sched_av"
    bs = tmp_path / "dyn_sched_bs"
    for d in (
        av / "base_model",
        av / "loraA",
        av / "loraB",
        av / "scheduler",
        av / "whisper-large-v3",
        bs / "tokenizer",
        bs / "text_encoder",
        bs / "vae",
    ):
        d.mkdir(parents=True)
    (av / "base_model" / "config.json").write_text(
        json.dumps(
            {
                "in_channels": 4,
                "out_channels": 4,
                "hidden_size": 16,
                "depth": 1,
                "num_heads": 2,
                "caption_channels": 16,
                "patch_size": [1, 2, 2],
                "adaln_tembed_dim": 16,
                "frequency_embedding_size": 16,
                "text_tokens_zero_pad": True,
                "audio_dim": 16,
                "audio_window": 5,
                "audio_blocks": 5,
                "audio_context_tokens": 2,
            }
        ),
        encoding="utf-8",
    )
    (av / "loraA" / "lora_config.json").write_text(json.dumps({"lora_rank": 4}), encoding="utf-8")
    (av / "loraB" / "lora_config.json").write_text(json.dumps({"lora_rank": 4}), encoding="utf-8")
    (av / "whisper-large-v3" / "config.json").write_text(
        json.dumps(
            {
                "d_model": 16,
                "encoder_layers": 4,
                "encoder_attention_heads": 2,
                "encoder_ffn_dim": 32,
                "num_mel_bins": 8,
                "max_source_positions": 1500,
                "activation_function": "gelu",
            }
        ),
        encoding="utf-8",
    )
    (av / "whisper-large-v3" / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "sampling_rate": 16000,
                "n_fft": 400,
                "hop_length": 160,
                "chunk_length": 30,
                "feature_size": 8,
            }
        ),
        encoding="utf-8",
    )
    (av / "scheduler" / "scheduler_config.json").write_text(
        json.dumps({"num_train_timesteps": 1000, "shift": 7.0, "use_dynamic_shifting": True}),
        encoding="utf-8",
    )
    (bs / "text_encoder" / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": 8,
                "d_model": 16,
                "d_kv": 8,
                "d_ff": 32,
                "num_layers": 1,
                "num_heads": 2,
                "eos_token_id": 1,
                "pad_token_id": 0,
            }
        ),
        encoding="utf-8",
    )
    (bs / "vae" / "config.json").write_text(
        json.dumps(
            {
                "base_dim": 8,
                "z_dim": 4,
                "dim_mult": [1, 1],
                "num_res_blocks": 1,
                "temperal_downsample": [True],
                "latents_mean": [0.0, 0.0, 0.0, 0.0],
                "latents_std": [1.0, 1.0, 1.0, 1.0],
            }
        ),
        encoding="utf-8",
    )
    (bs / "tokenizer" / "tokenizer.json").write_text(json.dumps(base_tok), encoding="utf-8")
    for p in (
        av / "base_model" / "m.safetensors",
        av / "whisper-large-v3" / "model.safetensors",
        bs / "text_encoder" / "m.safetensors",
        bs / "vae" / "m.safetensors",
    ):
        _write_safetensors(p, {"x": ("F32", np.zeros((1,), dtype=np.float32))})
    for p in (av / "loraA" / "lora.safetensors", av / "loraB" / "lora.safetensors"):
        _write_safetensors(
            p, {"blocks.0.attn.qkv.lora_down.weight": ("F32", np.zeros((4, 16), dtype=np.float32))}
        )
    with pytest.raises(ValueError, match="use_dynamic_shifting"):
        checkpoint.load_and_validate_checkpoint(av, base_dir=bs)

    # 4. linear_with_dual_lora preserves unscaled LoRA weights and accumulates alpha*scale in FP32
    class _SimTensor:
        def __init__(self, arr: np.ndarray, dt: str) -> None:
            self.arr = arr.astype(np.float32)
            self.dtype = dt
            self.shape = arr.shape

    def _to_bf16_f32(a: np.ndarray) -> np.ndarray:
        return checkpoint.bf16_u16_to_f32(checkpoint.f32_to_bf16_u16(a.astype(np.float32)))

    class _SimGraph(trt_graph.Graph):
        def __init__(self, store: checkpoint.SafetensorsStore) -> None:
            self.store = store
            self.quant = None
            self.trt = SimpleNamespace(bfloat16="bf16", float32="f32")

        def cast(self, x: _SimTensor, dt: str) -> _SimTensor:
            if dt == "bf16":
                return _SimTensor(_to_bf16_f32(x.arr), "bf16")
            return _SimTensor(x.arr.astype(np.float32), "f32")

        def const_like(self, arr: np.ndarray, dt: str) -> _SimTensor:
            return _SimTensor(_to_bf16_f32(arr) if dt == "bf16" else arr.astype(np.float32), dt)

        def const_f32(self, arr: np.ndarray) -> _SimTensor:
            return _SimTensor(arr.astype(np.float32), "f32")

        def const_bf16(self, arr: np.ndarray) -> _SimTensor:
            if arr.dtype == np.uint16:
                return _SimTensor(checkpoint.bf16_u16_to_f32(arr), "bf16")
            return _SimTensor(_to_bf16_f32(arr), "bf16")

        def linear_const(self, x: _SimTensor, w: _SimTensor, b: _SimTensor | None = None):
            out = x.arr @ w.arr.T
            if b is not None:
                out = out + b.arr
            return _SimTensor(_to_bf16_f32(out) if x.dtype == "bf16" else out, x.dtype)

        def reshape(self, x: _SimTensor, shape: tuple[int, ...]) -> _SimTensor:
            return _SimTensor(x.arr.reshape(shape), x.dtype)

        def mul(self, a: _SimTensor, b: _SimTensor) -> _SimTensor:
            assert a.dtype == b.dtype
            out = a.arr * b.arr
            return _SimTensor(_to_bf16_f32(out) if a.dtype == "bf16" else out, a.dtype)

        def add(self, a: _SimTensor, b: _SimTensor) -> _SimTensor:
            assert a.dtype == b.dtype
            out = a.arr + b.arr
            return _SimTensor(_to_bf16_f32(out) if a.dtype == "bf16" else out, a.dtype)

    # 4. linear_with_dual_lora preserves unscaled LoRA weights and accumulates BOTH A and B in FP32.
    # At y_bf16 = 128.0, BF16 ULP is 1.0 (half-ULP = 0.5). Each adapter contributes 0.3:
    # - BF16-rounded sequential add: bf16(128.0 + 0.3) -> 128.0, then bf16(128.0 + 0.3) -> 128.0!
    # - FP32 accumulation: 128.0 + 0.3 + 0.3 = 128.6 -> bf16(128.6) = 129.0!
    lora_dir = tmp_path / "lora_fp32_acc"
    lora_dir.mkdir()
    w_base = np.array([[128.0, 0.0], [0.0, 128.0]], dtype=np.float32)
    p = lora_key_prefix("blk.lin")
    w_down = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    w_up = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    alpha_a = np.float32(0.5)
    scale_a = np.float32(0.6)  # 1.0 * 0.5 * 0.6 = 0.3
    alpha_b = np.float32(0.75)
    scale_b = np.float32(0.4)  # 1.0 * 0.75 * 0.4 = 0.3
    _write_safetensors(lora_dir / "base.safetensors", {"blk.lin.weight": ("F32", w_base)})
    _write_safetensors(
        lora_dir / "lora_a.safetensors",
        {
            f"{p}.lora_down.weight": ("F32", w_down),
            f"{p}.lora_up.weight": ("F32", w_up),
            f"{p}.alpha_scale": ("F32", np.array([alpha_a], dtype=np.float32)),
        },
    )
    _write_safetensors(
        lora_dir / "lora_b.safetensors",
        {
            f"{p}.lora_down.weight": ("F32", w_down),
            f"{p}.lora_up.weight": ("F32", w_up),
            f"{p}.alpha_scale": ("F32", np.array([alpha_b], dtype=np.float32)),
        },
    )
    x_in = np.array([[1.0, 1.0]], dtype=np.float32)
    with (
        checkpoint.SafetensorsStore(lora_dir, single_file="base.safetensors") as base_st,
        checkpoint.SafetensorsStore(lora_dir, single_file="lora_a.safetensors") as lora_a_st,
        checkpoint.SafetensorsStore(lora_dir, single_file="lora_b.safetensors") as lora_b_st,
    ):
        sg = _SimGraph(base_st)
        out = sg.linear_with_dual_lora(
            _SimTensor(x_in, "bf16"),
            "blk.lin",
            lora_a_store=lora_a_st,
            lora_b_store=lora_b_st,
            lora_a_scale=_SimTensor(np.array([scale_a], dtype=np.float32), "f32"),
            lora_b_scale=_SimTensor(np.array([scale_b], dtype=np.float32), "f32"),
            bias=False,
            dtype="bf16",
        )
    np.testing.assert_array_equal(out.arr, np.array([[129.0, 129.0]], dtype=np.float32))

    # 5. Numbered safetensors shard without an index file is rejected as an incomplete snapshot
    partial_sharded = tmp_path / "avatar_sharded_no_index"
    for rel, body in (
        ("base_model/config.json", "{}"),
        ("base_model/diffusion_pytorch_model-00001-of-00004.safetensors", ""),
        ("loraA/lora.safetensors", ""),
        ("loraB/lora.safetensors", ""),
        ("scheduler/scheduler_config.json", "{}"),
        ("whisper-large-v3/config.json", "{}"),
        ("whisper-large-v3/preprocessor_config.json", "{}"),
        ("whisper-large-v3/model.safetensors", ""),
    ):
        fp = partial_sharded / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(body, encoding="utf-8")
    assert "base_model/*.safetensors.index.json" in checkpoint.missing_avatar_files(partial_sharded)

    # 6. Additional unsupported scheduler options are rejected before compilation
    for bad_key, bad_val in (
        ("invert_sigmas", True),
        ("use_karras_sigmas", True),
        ("shift_terminal", 0.02),
    ):
        (av / "scheduler" / "scheduler_config.json").write_text(
            json.dumps({"num_train_timesteps": 1000, "shift": 7.0, bad_key: bad_val}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=bad_key):
            checkpoint.load_and_validate_checkpoint(av, base_dir=bs)

    # 7. BundleByteBudget enforces both per-plan (8 GiB) and cumulative (64 GiB) native loader limits
    from families.longcat_video_avatar.model import _BundleByteBudget

    b1 = _BundleByteBudget(max_plan_bytes=100, max_total_bytes=250)
    b1.record("runtime.json", 50)
    b1.record("p0.plan", 100, is_plan=True)
    with pytest.raises(ValueError, match="Serialized plan section"):
        b1.record("p1.plan", 101, is_plan=True)
    with pytest.raises(ValueError, match="Cumulative bundle size"):
        b1.record("p2.plan", 101, is_plan=False)


def test_checkpoint_scheduler_and_numerical_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import math
    from types import SimpleNamespace

    from families.longcat_video_avatar import checkpoint, graph, vae_builder

    # 1. Canonical Whisper model.safetensors passes offline even with an incomplete alternate index
    snap = tmp_path / "avatar_with_alt_index"
    for rel, body in (
        ("base_model/config.json", "{}"),
        ("base_model/model.safetensors", ""),
        ("loraA/lora.safetensors", ""),
        ("loraB/lora.safetensors", ""),
        ("scheduler/scheduler_config.json", "{}"),
        ("whisper-large-v3/config.json", "{}"),
        ("whisper-large-v3/preprocessor_config.json", "{}"),
        ("whisper-large-v3/model.safetensors", ""),
        (
            "whisper-large-v3/model.fp32.safetensors.index.json",
            json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}}),
        ),
    ):
        fp = snap / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(body, encoding="utf-8")
    assert checkpoint.missing_avatar_files(snap) == []

    # 2. Tokenizer validator rejects added_token aliasing a different base vocab piece
    alias_tok = {
        "normalizer": {"type": "NFKC"},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
        "model": {
            "type": "Unigram",
            "unk_id": 2,
            "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0], [">", -1.0]],
        },
        "added_tokens": [{"id": 3, "content": "<spec>", "special": True, "normalized": False}],
    }
    with pytest.raises(ValueError, match="aliases base vocab"):
        checkpoint.validate_tokenizer_json(
            json.dumps(alias_tok).encode(), vocab_limit=4, eos_id=1, pad_id=0
        )

    # 3. Scheduler validation: missing file fails, omitted shift defaults to 1.0,
    #    stochastic_sampling=True rejected, and nonzero Whisper padding_value rejected.
    av = tmp_path / "avatar_scheduler_fixture"
    bs = tmp_path / "base_scheduler_fixture"
    for d in (
        av / "base_model",
        av / "loraA",
        av / "loraB",
        av / "scheduler",
        av / "whisper-large-v3",
        bs / "text_encoder",
        bs / "vae",
        bs / "tokenizer",
    ):
        d.mkdir(parents=True, exist_ok=True)
    _write_safetensors(
        av / "base_model" / "model.safetensors", {"w": ("F32", np.zeros((2, 2), dtype=np.float32))}
    )
    _write_safetensors(
        av / "loraA" / "lora.safetensors",
        {"b.ffn___lorahyphen___w1.lora_down.weight": ("F32", np.zeros((2, 4), dtype=np.float32))},
    )
    _write_safetensors(
        av / "loraB" / "lora.safetensors",
        {"b.ffn___lorahyphen___w1.lora_down.weight": ("F32", np.zeros((2, 4), dtype=np.float32))},
    )
    _write_safetensors(
        av / "whisper-large-v3" / "model.safetensors",
        {"w": ("F32", np.zeros((2, 2), dtype=np.float32))},
    )
    _write_safetensors(
        bs / "text_encoder" / "model.safetensors",
        {"w": ("F32", np.zeros((2, 2), dtype=np.float32))},
    )
    _write_safetensors(
        bs / "vae" / "model.safetensors", {"w": ("F32", np.zeros((2, 2), dtype=np.float32))}
    )
    (av / "base_model" / "config.json").write_text(
        json.dumps(
            {
                "in_channels": 4,
                "out_channels": 4,
                "hidden_size": 16,
                "depth": 1,
                "num_heads": 2,
                "caption_channels": 8,
                "audio_channels": 8,
                "adaln_tembed_dim": 8,
                "frequency_embedding_size": 8,
                "patch_size": [1, 2, 2],
                "vae_scale": 2,
            }
        ),
        encoding="utf-8",
    )
    (bs / "text_encoder" / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": 3,
                "d_model": 8,
                "d_kv": 4,
                "d_ff": 8,
                "num_layers": 1,
                "num_heads": 2,
            }
        ),
        encoding="utf-8",
    )
    (bs / "tokenizer" / "tokenizer.json").write_text(
        json.dumps(
            {
                "normalizer": {"type": "NFKC"},
                "pre_tokenizer": {
                    "type": "Metaspace",
                    "replacement": "\u2581",
                    "prepend_scheme": "always",
                },
                "model": {
                    "type": "Unigram",
                    "unk_id": 2,
                    "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]],
                },
            }
        ),
        encoding="utf-8",
    )
    (av / "whisper-large-v3" / "config.json").write_text(
        json.dumps(
            {
                "d_model": 8,
                "encoder_layers": 4,
                "encoder_attention_heads": 2,
                "encoder_ffn_dim": 16,
                "num_mel_bins": 16,
                "max_source_positions": 1500,
            }
        ),
        encoding="utf-8",
    )
    (av / "whisper-large-v3" / "preprocessor_config.json").write_text(
        json.dumps({"feature_size": 16, "padding_value": 0.0}), encoding="utf-8"
    )
    (bs / "vae" / "config.json").write_text(
        json.dumps(
            {
                "base_dim": 4,
                "z_dim": 4,
                "dim_mult": [1, 2],
                "num_res_blocks": 1,
                "temperal_downsample": [True],
                "latents_mean": [0.0, 0.0, 0.0, 0.0],
                "latents_std": [1.0, 1.0, 1.0, 1.0],
            }
        ),
        encoding="utf-8",
    )
    # Missing scheduler_config.json rejected
    with pytest.raises(FileNotFoundError):
        checkpoint.load_and_validate_checkpoint(av, base_dir=bs)
    # Omitted shift defaults to Diffusers reference 1.0 (not 7.0)
    (av / "scheduler" / "scheduler_config.json").write_text(
        json.dumps({"num_train_timesteps": 1000}), encoding="utf-8"
    )
    monkeypatch.setattr(checkpoint, "validate_checkpoint_tensors", lambda _cfg, _stores: None)
    cfg_default, stores, _ = checkpoint.load_and_validate_checkpoint(av, base_dir=bs)
    for st in stores.values():
        st.close()
    assert cfg_default.scheduler.shift == 1.0
    # stochastic_sampling=True rejected
    (av / "scheduler" / "scheduler_config.json").write_text(
        json.dumps({"num_train_timesteps": 1000, "shift": 7.0, "stochastic_sampling": True}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="stochastic_sampling"):
        checkpoint.load_and_validate_checkpoint(av, base_dir=bs)
    (av / "scheduler" / "scheduler_config.json").write_text(
        json.dumps({"num_train_timesteps": 1000, "shift": 7.0}), encoding="utf-8"
    )
    # Nonzero Whisper padding_value rejected
    (av / "whisper-large-v3" / "preprocessor_config.json").write_text(
        json.dumps({"feature_size": 16, "padding_value": -1.0}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="padding_value"):
        checkpoint.load_and_validate_checkpoint(av, base_dir=bs)

    # 4. Graph.linear_const preserves typed BF16/FP16 matmul+bias (avoiding FP32 weight constant-folding)
    def _round_dt(arr: np.ndarray, dt: str) -> np.ndarray:
        if dt == "bf16":
            return checkpoint.bf16_u16_to_f32(checkpoint.f32_to_bf16_u16(arr.astype(np.float32)))
        if dt == "fp16":
            return arr.astype(np.float16).astype(np.float32)
        return arr.astype(np.float32)

    class _NumTensor:
        def __init__(self, arr: np.ndarray, dtype: str) -> None:
            self.arr = arr.astype(np.float32)
            self.dtype = dtype
            self.shape = self.arr.shape

    class _TypedLinearGraph:
        linear_const = graph.Graph.linear_const

        def __init__(self) -> None:
            self.trt = SimpleNamespace(bfloat16="bf16", float16="fp16", float32="f32")
            self.matmul_dtypes: list[str] = []

        def reshape(self, x: _NumTensor, shape: tuple[int, ...]) -> _NumTensor:
            return _NumTensor(x.arr.reshape(shape), x.dtype)

        def matmul(self, a: _NumTensor, b: _NumTensor, *, trans_b: bool = False) -> _NumTensor:
            assert a.dtype == b.dtype
            self.matmul_dtypes.append(a.dtype)
            rhs = np.swapaxes(b.arr, -1, -2) if trans_b else b.arr
            return _NumTensor(_round_dt(a.arr @ rhs, a.dtype), a.dtype)

        def add(self, a: _NumTensor, b: _NumTensor) -> _NumTensor:
            assert a.dtype == b.dtype
            return _NumTensor(_round_dt(a.arr + b.arr, a.dtype), a.dtype)

    tlg = _TypedLinearGraph()
    x_c = np.array([[2.0, 3.0]], dtype=np.float32)
    w_c = np.array([[1.5, -0.5]], dtype=np.float32)
    b_c = np.array([0.25], dtype=np.float32)
    for dt in ("bf16", "fp16"):
        y = tlg.linear_const(
            _NumTensor(_round_dt(x_c, dt), dt),
            _NumTensor(_round_dt(w_c, dt), dt),
            _NumTensor(_round_dt(b_c, dt), dt),
        )
        assert y.dtype == dt
        np.testing.assert_allclose(y.arr, np.array([[1.75]], dtype=np.float32), atol=0.0, rtol=0.0)
    assert tlg.matmul_dtypes == ["bf16", "fp16"]

    # 5. _wan_rms_norm_2d and _wan_rms_norm_3d match F.normalize(..., eps=1e-12) for small BF16 inputs
    class _NormNet:
        def add_reduce(self, x: _NumTensor, _op, axis_bit: int, keepdims: bool):
            axis = int(round(math.log2(axis_bit)))
            return SimpleNamespace(
                get_output=lambda _i: _NumTensor(
                    np.sum(x.arr, axis=axis, keepdims=keepdims), x.dtype
                )
            )

        def add_unary(self, x: _NumTensor, op):
            assert op == "SQRT"
            return SimpleNamespace(get_output=lambda _i: _NumTensor(np.sqrt(x.arr), x.dtype))

        def add_elementwise(self, a: _NumTensor, b: _NumTensor, op):
            assert op == "MAX"
            return SimpleNamespace(
                get_output=lambda _i: _NumTensor(np.maximum(a.arr, b.arr), a.dtype)
            )

    class _NormGraph:
        def __init__(self, gamma: np.ndarray) -> None:
            self.trt = SimpleNamespace(
                bfloat16="bf16",
                float32="f32",
                ReduceOperation=SimpleNamespace(SUM="SUM"),
                UnaryOperation=SimpleNamespace(SQRT="SQRT"),
                ElementWiseOperation=SimpleNamespace(MAX="MAX"),
            )
            self.net = _NormNet()
            self.store = SimpleNamespace(read_f32=lambda _name: gamma.astype(np.float32))

        def cast(self, x: _NumTensor, dt: str) -> _NumTensor:
            return _NumTensor(_round_dt(x.arr, dt), dt)

        def scalar(self, v: float, rank: int) -> _NumTensor:
            return _NumTensor(np.full((1,) * rank, v, dtype=np.float32), "f32")

        def const_f32(self, arr: np.ndarray) -> _NumTensor:
            return _NumTensor(np.asarray(arr, dtype=np.float32), "f32")

        def mul(self, a: _NumTensor, b: _NumTensor) -> _NumTensor:
            return _NumTensor(a.arr * b.arr, a.dtype)

        def div(self, a: _NumTensor, b: _NumTensor) -> _NumTensor:
            return _NumTensor(a.arr / b.arr, a.dtype)

    gamma = np.array([1.0, 2.0, 0.5, 1.5], dtype=np.float32)
    ng = _NormGraph(gamma)
    # Small nonzero BF16 vector with L2 norm ~1e-8 (far below old sqrt(1e-12)=1e-6 floor, above 1e-12)
    x2d = _round_dt(
        np.array([1e-8, -2e-8, 0.5e-8, 1.5e-8], dtype=np.float32).reshape(1, 4, 1, 1), "bf16"
    )
    out2d = vae_builder._wan_rms_norm_2d(ng, _NumTensor(x2d, "bf16"), "g", 4, "bf16")
    ref2d = _round_dt(
        (x2d / np.maximum(np.linalg.norm(x2d, axis=1, keepdims=True), 1e-12))
        * (gamma.reshape(1, 4, 1, 1) * math.sqrt(4.0)),
        "bf16",
    )
    np.testing.assert_allclose(out2d.arr, ref2d, rtol=1e-3, atol=1e-4)
    assert np.max(np.abs(out2d.arr)) > 1.0  # would collapse to ~0.01 under sqrt(sum_sq + 1e-12)

    x3d = x2d.reshape(1, 4, 1, 1, 1)
    out3d = vae_builder._wan_rms_norm_3d(ng, _NumTensor(x3d, "bf16"), "g", 4, "bf16")
    ref3d = ref2d.reshape(1, 4, 1, 1, 1)
    np.testing.assert_allclose(out3d.arr, ref3d, rtol=1e-3, atol=1e-4)

    # All-zero vector exercises the 1e-12 denominator floor and returns finite zeros in both ranks
    z2d = np.zeros((1, 4, 1, 1), dtype=np.float32)
    zout2d = vae_builder._wan_rms_norm_2d(ng, _NumTensor(z2d, "bf16"), "g", 4, "bf16")
    assert np.all(np.isfinite(zout2d.arr)) and np.all(zout2d.arr == 0.0)
    z3d = np.zeros((1, 4, 1, 1, 1), dtype=np.float32)
    zout3d = vae_builder._wan_rms_norm_3d(ng, _NumTensor(z3d, "bf16"), "g", 4, "bf16")
    assert np.all(np.isfinite(zout3d.arr)) and np.all(zout3d.arr == 0.0)

    # 5 MiB safetensors index accepted identically by discovery and SafetensorsStore (32 MiB cap)
    big_idx_comp = tmp_path / "comp_5mib_idx"
    big_idx_comp.mkdir()
    _write_safetensors(
        big_idx_comp / "shard-00001-of-00001.safetensors",
        {"w0": ("F32", np.ones((2,), dtype=np.float32))},
    )
    pad_spaces = " " * (5 * 1024 * 1024)
    (big_idx_comp / "model.safetensors.index.json").write_text(
        '{"weight_map": {"w0": "shard-00001-of-00001.safetensors"}' + pad_spaces + "}",
        encoding="utf-8",
    )
    assert checkpoint._missing_component_weights(big_idx_comp, "text_encoder") == []

    # Default _BundleByteBudget reserves 1 MiB for trtmc.provenance.json written in finish()
    from families.longcat_video_avatar import model as lva_model

    default_budget = lva_model._BundleByteBudget()
    assert (
        default_budget.max_total_bytes
        == lva_model._MAX_CUMULATIVE_BUNDLE_BYTES - lva_model._PROVENANCE_RESERVE_BYTES
    )
