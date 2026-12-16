# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.sew.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_headless_encoder_exposes_frame_features():
    support = describe(ModelMetadata(config={"model_type": "sew", "architectures": ["SEWModel"]}, model_index={}))
    assert support.tasks == ("audio_to_frame_features",)
    assert support.default_task == "audio_to_frame_features"


def test_other_speech_models_are_not_claimed():
    assert describe(ModelMetadata(config={"model_type": "wav2vec2"}, model_index={})) is None
    assert describe(ModelMetadata(config={"model_type": "sew", "architectures": ["SEWForCTC"]},
                                  model_index={})) is None
