# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.glmasr.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


@pytest.mark.parametrize("model_type", ["glmasr", "glm_asr"])
def test_checkpoint_declares_speech_transcription(model_type):
    support = describe(ModelMetadata(config={"model_type": model_type}, model_index={}))
    assert support is not None
    assert support.tasks == ("speech_transcription",)
    assert support.default_task == "speech_transcription"


def test_unrelated_checkpoint_is_not_claimed():
    assert describe(ModelMetadata(config={"model_type": "unrelated"}, model_index={})) is None
