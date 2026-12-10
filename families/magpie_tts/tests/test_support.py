# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.magpie_tts.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_complete_and_streaming_speech_discovery():
    support = describe(ModelMetadata(config={"model_type": "magpie_tts"}, model_index={}))
    assert support.default_task == "text_to_speech"
    assert set(support.tasks) == {"text_to_speech", "streaming_text_to_speech", "audio_generation"}
