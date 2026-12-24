# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.granite_speech_plus.support import describe


def test_exact_owner():
    family, support = resolve_family(
        ModelMetadata(config={"model_type": "granite_speech_plus"}, model_index={})
    )
    assert family == "granite_speech_plus" and support.default_task == "speech_transcription"
    assert support.default_precision == "bf16"
    assert describe(ModelMetadata(config={"model_type": "granite_speech"}, model_index={})) is None
