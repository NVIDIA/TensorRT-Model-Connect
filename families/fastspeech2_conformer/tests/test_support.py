# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.fastspeech2_conformer.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_real_english_speech_default():
    support = describe(
        ModelMetadata(config={"architectures": ["FastSpeech2ConformerModel"]}, model_index={})
    )
    assert support.tasks == ("text_to_speech",)
    assert support.default_task == "text_to_speech"
    assert support.default_precision == "fp16"
    assert {(item.precision, item.quantization) for item in support.variants} == {
        ("fp16", None),
        ("fp32", None),
    }


def test_vocoder_is_not_claimed_as_a_text_model():
    assert (
        describe(
            ModelMetadata(config={"architectures": ["FastSpeech2ConformerHifiGan"]}, model_index={})
        )
        is None
    )
