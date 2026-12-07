# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.musicflamingo.support import ARCHITECTURE, MODEL_TYPE, describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_music_flamingo_owns_audio_conditioned_text():
    metadata = ModelMetadata(config={"model_type": MODEL_TYPE, "architectures": [ARCHITECTURE]}, model_index={})
    support = describe(metadata)
    assert support is not None
    assert support.tasks == ("audio_text_to_text",)
    assert support.default_task == "audio_text_to_text"
    assert support.default_precision == "bf16"


@pytest.mark.parametrize(
    ("model_type", "architectures"),
    [
        ("audioflamingo3", [ARCHITECTURE]),
        (MODEL_TYPE, ["AudioFlamingo3ForConditionalGeneration"]),
        (MODEL_TYPE, ARCHITECTURE),
        (MODEL_TYPE, [ARCHITECTURE, "Qwen2ForCausalLM"]),
    ],
)
def test_foreign_or_ambiguous_metadata_is_not_owned(model_type, architectures):
    metadata = ModelMetadata(config={"model_type": model_type, "architectures": architectures}, model_index={})
    assert describe(metadata) is None
