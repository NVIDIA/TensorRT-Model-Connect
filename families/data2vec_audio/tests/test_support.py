# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.data2vec_audio.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_ctc_checkpoint_defaults_to_transcription():
    support = describe(ModelMetadata(
        config={"model_type": "data2vec-audio", "architectures": ["Data2VecAudioForCTC"]},
        model_index={},
    ))
    assert support is not None
    assert support.tasks == ("speech_transcription",)
    assert support.default_task == "speech_transcription"
    assert support.default_precision == "fp32"


def test_encoder_and_other_heads_do_not_offer_transcription():
    for architecture in ("Data2VecAudioModel", "Data2VecAudioForSequenceClassification", "WavLMForCTC"):
        support = describe(ModelMetadata(
            config={"model_type": "data2vec-audio", "architectures": [architecture]},
            model_index={},
        ))
        assert support is None
