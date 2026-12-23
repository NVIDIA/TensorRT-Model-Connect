# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

from families.unispeech.support import describe


def test_unispeech_large_pretraining_resolves_to_frame_features():
    config = {
        "model_type": "unispeech",
        "architectures": ["UniSpeechForPreTraining"],
        "hidden_size": 1024,
        "num_hidden_layers": 24,
    }
    family, support = resolve_family(ModelMetadata(config, {}))
    assert family == "unispeech"
    assert support.tasks == ("audio_features",)
    assert support.default_precision == "fp16"
    assert describe(ModelMetadata({**config, "architectures": ["UniSpeechForCTC"]}, {})) is None
    assert describe(ModelMetadata({**config, "model_type": "unispeech-sat"}, {})) is None
