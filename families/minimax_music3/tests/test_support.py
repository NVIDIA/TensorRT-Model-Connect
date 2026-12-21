# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.minimax_music3.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_minimax_music3_declares_text_to_audio():
    for name in ("minimax_music3", "minimaxmusic3"):
        support = describe(ModelMetadata(config={"model_type": name}, model_index={}))
        assert support is not None and support.default_task == "text_to_audio"
        assert support.tasks == ("text_to_audio", "audio_generation")
    assert describe(ModelMetadata(config={"model_type": "llama"}, model_index={})) is None
