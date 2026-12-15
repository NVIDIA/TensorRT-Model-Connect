# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free support resolution tests for longcat_video_avatar."""

from __future__ import annotations

import json
from pathlib import Path

from families.longcat_video_avatar.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_longcat_video_avatar_checkpoint_has_one_owner_by_model_name() -> None:
    family, support = resolve_family(ModelMetadata({"model_name": "LongCat-Video-Avatar-1.6"}, {}))
    assert family == "longcat_video_avatar"
    assert support.tasks == ("audio_image_text_to_video",)
    assert support.default_task == "audio_image_text_to_video"
    assert support.default_precision == "bf16"
    assert len(support.variants) == 1
    assert support.variants[0].precision == "bf16"
    assert support.variants[0].quantization is None


def test_longcat_video_avatar_checkpoint_matches_layout_files() -> None:
    metadata = ModelMetadata(
        {},
        {},
        files=frozenset(
            {
                "base_model/config.json",
                "loraA/lora.safetensors",
                "loraB/lora.safetensors",
                "whisper-large-v3/config.json",
            }
        ),
    )
    family, support = resolve_family(metadata)
    assert family == "longcat_video_avatar"
    assert support.default_task == "audio_image_text_to_video"


def test_longcat_video_avatar_rejects_unrelated_longcat_models() -> None:
    for other in ("LongCatAudioDiTPipeline", "LongCatImageEditPipeline", "LongCatVideoPipeline"):
        assert describe(ModelMetadata({}, {"_class_name": other})) is None
    assert describe(ModelMetadata({"model_type": "longcat_audio_dit"}, {})) is None
    assert describe(ModelMetadata({}, {}, files=frozenset({"base_model/config.json"}))) is None
    # Explicit different model_name must NOT be accepted via file-layout fallback.
    full_layout = frozenset(
        {
            "base_model/config.json",
            "loraA/lora.safetensors",
            "loraB/lora.safetensors",
            "whisper-large-v3/config.json",
        }
    )
    assert (
        describe(ModelMetadata({"model_name": "LongCat-Video-Avatar-1.5"}, {}, files=full_layout))
        is None
    )
    assert (
        describe(ModelMetadata({}, {"model_name": "LongCat-Video-Avatar-1.5"}, files=full_layout))
        is None
    )


def test_longcat_video_avatar_manifest_declares_profile_and_task() -> None:
    manifest_path = (
        Path(__file__).resolve().parent / "manifests" / "longcat-video-avatar-1.6-480p.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["name"] == "longcat-video-avatar-1.6-480p"
    assert manifest["family"] == "longcat_video_avatar"
    assert manifest["task"] == "audio_image_text_to_video"
    assert manifest["precision"] == "bf16"
    assert manifest["hf_id"] == "meituan-longcat/LongCat-Video-Avatar-1.6"
    assert manifest["hf_revision"] == "acfc628244201fc53fb6fe8a8903c5bac9bdf68f"
    assert manifest["hf_dependencies"][0]["repo_id"] == "meituan-longcat/LongCat-Video"
    assert manifest["hf_dependencies"][0]["revision"] == "03b55529b1d1d4045f5fbe14d65c8c6e8116b278"
