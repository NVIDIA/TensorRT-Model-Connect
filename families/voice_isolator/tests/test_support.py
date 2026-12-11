# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.voice_isolator.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_official_snapshot_identity_resolves_to_audio_to_audio():
    metadata = ModelMetadata(
        config={}, model_index={}, files=("denoiser.safetensors", "denoiser_realtime.safetensors")
    )
    family, support = resolve_family(metadata)
    assert family == "voice_isolator"
    assert describe(metadata) == support
    assert support.tasks == ("audio_to_audio",)
    assert support.default_task == "audio_to_audio"
    assert support.default_precision == "fp32"


def test_unrelated_or_incomplete_snapshots_are_not_claimed():
    for files in (
        (),
        ("model.safetensors",),
        ("denoiser.safetensors",),
        ("denoiser_realtime.safetensors",),
    ):
        assert describe(ModelMetadata({}, {}, files)) is None
