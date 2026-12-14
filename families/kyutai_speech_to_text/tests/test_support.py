# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.kyutai_speech_to_text.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_checkpoint_resolves_to_speech_transcription():
    support = describe(ModelMetadata(config={
        "model_type": "kyutai_speech_to_text",
        "architectures": ["KyutaiSpeechToTextForConditionalGeneration"],
    }, model_index={}))
    assert support is not None
    assert support.tasks == ("speech_transcription",)
    assert support.default_task == "speech_transcription"
    assert support.default_precision == "fp32"


def test_kyutai_base_model_has_no_transcription_head():
    assert describe(ModelMetadata(config={
        "model_type": "kyutai_speech_to_text",
        "architectures": ["KyutaiSpeechToTextModel"],
    }, model_index={})) is None
