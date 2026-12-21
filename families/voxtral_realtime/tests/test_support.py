# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_voxtral_realtime_checkpoint_has_one_owner():
    metadata = ModelMetadata(
        {"model_type": "voxtral_realtime", "architectures": ["VoxtralRealtimeForConditionalGeneration"]},
        {},
    )
    family, support = resolve_family(metadata)
    assert family == "voxtral_realtime"
    assert support.default_task == "speech_transcription"
    assert support.default_precision == "bf16"
