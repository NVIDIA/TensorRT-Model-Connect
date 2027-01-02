# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.joy_echo.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_complete_dmd_release_has_one_meaningful_task():
    result = describe(
        ModelMetadata(
            config={},
            model_index={},
            files=("modular_model_index.json", "echo15_full_dmd/checkpoint.json"),
        )
    )
    assert result.tasks == ("text_to_audio_video",)
    assert result.default_task == "text_to_audio_video"


def test_unrelated_or_incomplete_modular_pipeline_is_not_claimed():
    assert (
        describe(ModelMetadata(config={}, model_index={}, files=("modular_model_index.json",)))
        is None
    )
