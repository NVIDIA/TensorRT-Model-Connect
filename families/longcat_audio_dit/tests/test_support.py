# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.longcat_audio_dit.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_prompt_conditioned_audio_has_a_meaningful_default():
    support = describe(ModelMetadata(config={}, model_index={"_class_name": "LongCatAudioDiTPipeline"}))
    assert support.tasks == ("text_to_audio",)
    assert support.default_task == "text_to_audio"


def test_other_audio_pipelines_are_not_claimed():
    assert describe(ModelMetadata(config={}, model_index={"_class_name": "StableAudioPipeline"})) is None
