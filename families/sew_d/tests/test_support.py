# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.sew_d.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_ctc_checkpoint_has_fp16_speech_transcription():
    support = describe(
        ModelMetadata(
            config={"model_type": "sew-d", "architectures": ["SEWDForCTC"]},
            model_index={},
        )
    )
    assert support is not None
    assert support.tasks == ("speech_transcription",)
    assert support.default_task == "speech_transcription"
    assert support.default_precision == "fp16"
    assert {(item.precision, item.quantization) for item in support.variants} == {
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    }


def test_other_heads_and_backbones_are_not_claimed():
    for model_type, architecture in (
        ("sew-d", "SEWDForSequenceClassification"),
        ("sew-d", "SEWDModel"),
        ("sew", "SEWForCTC"),
        ("wav2vec2", "Wav2Vec2ForCTC"),
    ):
        config = {"model_type": model_type, "architectures": [architecture]}
        assert describe(ModelMetadata(config=config, model_index={})) is None
