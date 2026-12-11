# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free checks of the standalone checkpoint identity."""

from families.vibevoice_acoustic_tokenizer.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_model_type_owns_audio_reconstruction():
    support = describe(
        ModelMetadata(config={"model_type": "vibevoice_acoustic_tokenizer"}, model_index={})
    )
    assert support is not None
    assert support.tasks == ("audio_to_audio",)
    assert support.default_task == "audio_to_audio"
    assert support.default_precision == "fp32"


def test_architecture_owns_audio_reconstruction():
    support = describe(
        ModelMetadata(config={"architectures": ["VibeVoiceAcousticTokenizerModel"]}, model_index={})
    )
    assert support is not None
    assert support.default_task == "audio_to_audio"


def test_other_vibevoice_families_are_not_claimed():
    for model_type in ("vibevoice", "vibevoice_asr", "vibevoice_acoustic_tokenizer_encoder"):
        assert describe(ModelMetadata(config={"model_type": model_type}, model_index={})) is None
