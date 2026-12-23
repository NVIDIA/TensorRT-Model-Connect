# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.unispeech_sat.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_unispeech_sat_xvector_selects_the_speaker_embedding_task():
    config = {
        "model_type": "unispeech-sat",
        "architectures": ["UniSpeechSatForXVector"],
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "xvector_output_dim": 512,
    }
    support = describe(ModelMetadata(config=config, model_index={}))
    assert support.default_task == "audio_to_speaker_embedding"
    assert support.tasks == ("audio_to_speaker_embedding",)
    assert support.default_precision == "fp16"

    config["architectures"] = ["UniSpeechSatForCTC"]
    assert describe(ModelMetadata(config=config, model_index={})) is None
