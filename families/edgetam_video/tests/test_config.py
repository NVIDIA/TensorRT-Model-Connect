# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration and processor validation tests for edgetam_video."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from families.edgetam_video import config as config_module


def _write_minimal_checkpoint(root: Path, *, cfg_overrides: dict | None = None) -> Path:
    cfg = {
        "model_type": "edgetam_video",
        "architectures": ["EdgeTamVideoModel"],
        "vision_config": {"model_type": "edgetam_vision_model"},
        "enable_occlusion_spatial_embedding": False,
        "enable_temporal_pos_encoding_for_object_pointers": False,
    }
    if cfg_overrides:
        cfg.update(cfg_overrides)
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "video_preprocessor_config.json").write_text(
        json.dumps(
            {
                "do_convert_rgb": True,
                "do_normalize": True,
                "do_rescale": True,
                "do_resize": True,
                "image_mean": [0.485, 0.456, 0.406],
                "image_std": [0.229, 0.224, 0.225],
                "resample": 2,
                "rescale_factor": 1.0 / 255.0,
                "size": {"height": 1024, "width": 1024},
            }
        ),
        encoding="utf-8",
    )
    return root


def test_omitted_fields_resolve_to_reference_defaults(tmp_path: Path) -> None:
    _write_minimal_checkpoint(tmp_path, cfg_overrides={})
    # Also omit optional flags so EdgeTamVideoConfig defaults (True) apply.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "edgetam_video",
                "vision_config": {"model_type": "edgetam_vision_model"},
            }
        ),
        encoding="utf-8",
    )
    loaded = config_module.load(tmp_path)
    assert loaded.image_size == 1024
    assert loaded.backbone_architecture == "repvit_m1"
    assert loaded.enable_occlusion_spatial_embedding is True
    assert loaded.enable_temporal_pos_encoding_for_object_pointers is True
    assert loaded.num_maskmem == 7
    assert loaded.low_res_mask_size == 256
    assert loaded.spatial_memory_tokens_per_frame == 512


def test_explicit_false_flags_preserved(tmp_path: Path) -> None:
    _write_minimal_checkpoint(tmp_path)
    loaded = config_module.load(tmp_path)
    assert loaded.enable_occlusion_spatial_embedding is False
    assert loaded.enable_temporal_pos_encoding_for_object_pointers is False

    # Architectures-only checkpoint (omitting model_type) is accepted by both support and config.load.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["EdgeTamVideoModel"],
                "vision_config": {"model_type": "edgetam_vision_model"},
            }
        ),
        encoding="utf-8",
    )
    arch_loaded = config_module.load(tmp_path)
    assert arch_loaded.image_size == 1024


def test_rejects_duplicate_keys_and_raw_nul(tmp_path: Path) -> None:
    _write_minimal_checkpoint(tmp_path)
    (tmp_path / "config.json").write_text(
        '{"model_type": "edgetam_video", "image_size": 1024, "image_size": 1024}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="repeats key"):
        config_module.load(tmp_path)

    (tmp_path / "config.json").write_bytes(b'{"model_type": "edgetam_video"}\x00')
    with pytest.raises(ValueError, match="NUL"):
        config_module.load(tmp_path)


@pytest.mark.parametrize(
    "override,err_type",
    [
        ({"image_size": 1024.0}, ValueError),
        ({"image_size": True}, ValueError),
        ({"image_size": 512}, ValueError),
        ({"num_maskmem": None}, ValueError),
        ({"num_maskmem": 32}, ValueError),
        ({"num_maskmem": 7, "max_cond_frame_num": 27}, ValueError),
        ({"max_cond_frame_num": 0}, ValueError),
        ({"max_cond_frame_num": 1}, ValueError),
        ({"sigmoid_scale_for_mem_enc": 3.0e38, "sigmoid_bias_for_mem_enc": 3.0e38}, ValueError),
        ({"vision_config": {}}, NotImplementedError),
        ({"vision_config": {"model_type": "sam2_vision_model"}}, NotImplementedError),
        (
            {
                "perceiver_resampler_hidden_size": 18,
                "memory_encoder_output_channels": 18,
            },
            ValueError,
        ),
        ({"mask_downsampler_kernel_size": 3, "mask_downsampler_padding": 0}, ValueError),
        ({"memory_attention_rope_theta": 1e-38}, ValueError),
        ({"mask_decoder_config": {"dynamic_multimask_stability_delta": 3.4028235e38}}, ValueError),
        ({"perceiver_resampler_num_attention_heads": 2}, ValueError),
        (
            {
                "vision_config": {
                    "model_type": "edgetam_vision_model",
                    "backbone_config": {
                        "architecture": "repvit_m1",
                        "model_args": {"features_only": True, "in_chans": 3.0},
                    },
                }
            },
            ValueError,
        ),
        (
            {
                "vision_config": {
                    "model_type": "edgetam_vision_model",
                    "backbone_config": {"architecture": "repvit_m1"},
                }
            },
            NotImplementedError,
        ),
        (
            {
                "vision_config": {
                    "model_type": "edgetam_vision_model",
                    "backbone_config": {
                        "architecture": "repvit_m1",
                        "model_args": {"features_only": True, "out_indices": [0, True, 2, 3]},
                    },
                }
            },
            NotImplementedError,
        ),
        (
            {
                "vision_config": {
                    "model_type": "edgetam_vision_model",
                    "backbone_config": {},
                }
            },
            NotImplementedError,
        ),
        (
            {
                "vision_config": {
                    "model_type": "edgetam_vision_model",
                    "backbone_config": {"architecture": "resnet50"},
                }
            },
            NotImplementedError,
        ),
    ],
)
def test_rejects_coerced_or_unsupported_values(
    tmp_path: Path, override: dict, err_type: type[Exception]
) -> None:
    _write_minimal_checkpoint(tmp_path, cfg_overrides=override)
    with pytest.raises(err_type):
        config_module.load(tmp_path)


def test_rejects_nonfinite_or_overflowing_normalization() -> None:
    assert config_module.normalization_is_finite(
        1.0 / 255.0, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    )
    assert not config_module.normalization_is_finite(
        1.0 / 255.0, (0.485, 0.456, 0.406), (0.0, 0.224, 0.225)
    )
    assert not config_module.normalization_is_finite(
        1.0 / 255.0, (0.485, 0.456, 0.406), (1e-39, 0.224, 0.225)
    )
    assert not config_module.normalization_is_finite(
        1.0 / 255.0, (0.485, 0.456, 0.406), (float("inf"), 0.224, 0.225)
    )
    # Double value whose fused inv_std sits just above FLT_MAX (rounds down in float32 if unchecked)
    assert not config_module.normalization_is_finite(
        1.0 / 255.0, (0.0, 0.0, 0.0), (1.0 / (255.0 * 3.4028235e38), 0.224, 0.225)
    )


def test_rejects_numeric_coercion_on_processor_flags(tmp_path: Path) -> None:
    _write_minimal_checkpoint(tmp_path)
    proc = json.loads((tmp_path / "video_preprocessor_config.json").read_text(encoding="utf-8"))
    proc["do_center_crop"] = 0
    (tmp_path / "video_preprocessor_config.json").write_text(json.dumps(proc), encoding="utf-8")
    with pytest.raises(ValueError, match="boolean"):
        config_module.load(tmp_path)

    proc["do_center_crop"] = False
    proc["do_resize"] = None
    (tmp_path / "video_preprocessor_config.json").write_text(json.dumps(proc), encoding="utf-8")
    with pytest.raises(ValueError, match="boolean"):
        config_module.load(tmp_path)

    # Smaller model with omitted processor size fails because Sam2VideoProcessor defaults size to 1024x1024.
    _write_minimal_checkpoint(
        tmp_path,
        cfg_overrides={
            "image_size": 512,
            "vision_config": {
                "model_type": "edgetam_vision_model",
                "backbone_feature_sizes": [[128, 128], [64, 64], [32, 32]],
            },
            "prompt_encoder_config": {"image_size": 512},
            "memory_attention_rope_feat_sizes": [32, 32],
        },
    )
    proc_no_size = {
        k: v
        for k, v in json.loads(
            (tmp_path / "video_preprocessor_config.json").read_text(encoding="utf-8")
        ).items()
        if k != "size"
    }
    (tmp_path / "video_preprocessor_config.json").write_text(
        json.dumps(proc_no_size), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="image_size=512"):
        config_module.load(tmp_path)

    # Oversized 4096x4096 / 1024-channel configuration with valid pointer capacity & matching processor size
    # reaches and triggers the minimum session footprint admission check.
    _write_minimal_checkpoint(
        tmp_path,
        cfg_overrides={
            "image_size": 4096,
            "max_object_pointers_in_encoder": 4,
            "vision_config": {
                "model_type": "edgetam_vision_model",
                "fpn_hidden_size": 1024,
                "backbone_feature_sizes": [[1024, 1024], [512, 512], [256, 256]],
            },
            "prompt_encoder_config": {"image_size": 4096, "hidden_size": 1024},
            "mask_decoder_config": {"hidden_size": 1024},
            "memory_attention_hidden_size": 1024,
            "memory_attention_rope_feat_sizes": [256, 256],
            "perceiver_resampler_hidden_size": 256,
            "perceiver_resampler_attention_head_dim": 256,
            "memory_encoder_hidden_size": 1024,
            "memory_encoder_output_channels": 256,
            "mask_downsampler_embed_dim": 1024,
            "memory_fuser_embed_dim": 1024,
        },
    )
    proc_4096 = json.loads(
        (tmp_path / "video_preprocessor_config.json").read_text(encoding="utf-8")
    )
    proc_4096["size"] = {"height": 4096, "width": 4096}
    (tmp_path / "video_preprocessor_config.json").write_text(
        json.dumps(proc_4096), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="minimum session footprint"):
        config_module.load(tmp_path)


def test_float32_normalization_runtime_scale_validation(tmp_path: Path) -> None:
    _write_minimal_checkpoint(tmp_path)
    proc = json.loads((tmp_path / "video_preprocessor_config.json").read_text(encoding="utf-8"))
    # UInt8 stays finite when rescale_factor=1.0 ((255 - (-2e38)) / 0.8 == 2.5e38 <= FLT_MAX),
    # whereas Float32 [0, 1] normalization ((1.25 - (-2e38)) / 0.5 == 4.0e38 > FLT_MAX) overflows!
    proc["rescale_factor"] = 1.0
    proc["image_mean"] = [-2.0e38, -2.0e38, -2.0e38]
    proc["image_std"] = [0.5, 0.5, 0.5]
    (tmp_path / "video_preprocessor_config.json").write_text(json.dumps(proc), encoding="utf-8")
    with pytest.raises(ValueError, match="finite float32 pixels"):
        config_module.load(tmp_path)

    # With rescale_factor=1e36, mean=0, std=0.8: UInt8 (255 / 0.8e-36 == 3.1875e38 <= FLT_MAX) and
    # unrescaled Float32 (1.25 / 0.8 == 1.5625) are both finite, whereas the old Float32 formula
    # (1.25 * 255e36 / 0.8 == 3.984e38 > FLT_MAX) overflowed!
    proc["rescale_factor"] = 1.0e36
    proc["image_mean"] = [0.0, 0.0, 0.0]
    proc["image_std"] = [0.8, 0.8, 0.8]
    (tmp_path / "video_preprocessor_config.json").write_text(json.dumps(proc), encoding="utf-8")
    loaded = config_module.load(tmp_path)
    assert loaded.rescale_factor == pytest.approx(1.0e36)

    # Explicit null on model_type or architectures must be rejected even when the other is valid.
    cfg = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    cfg["architectures"] = None
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="architectures"):
        config_module.load(tmp_path)
