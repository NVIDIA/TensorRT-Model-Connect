# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.speech_to_text.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_declared_task():
    support = describe(ModelMetadata(
        config={"model_type": "speech_to_text", "architectures": ["Speech2TextForConditionalGeneration"]}, model_index={}
    ))
    assert support is not None
    assert support.tasks == ("speech_transcription",)
    assert support.default_task == "speech_transcription"
    assert support.default_precision == "fp32"


def test_base_model_has_no_asr_head():
    assert describe(ModelMetadata(
        config={"model_type": "speech_to_text", "architectures": ["Speech2TextModel"]}, model_index={}
    )) is None
