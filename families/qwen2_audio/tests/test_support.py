# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.qwen2_audio.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_qwen2_audio_owns_audio_conditioned_text():
    config = {"model_type": "qwen2_audio", "architectures": ["Qwen2AudioForConditionalGeneration"]}
    support = describe(ModelMetadata(config=config, model_index={}))
    assert support is not None
    assert support.tasks == ("audio_text_to_text",)
    assert support.default_task == "audio_text_to_text"
    assert support.default_precision == "bf16"


def test_text_only_qwen2_does_not_resolve_to_the_audio_family():
    config = {"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}
    assert describe(ModelMetadata(config=config, model_index={})) is None
