# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.encodec.support import describe


def test_encodec_codec_owner():
    family, support = resolve_family(
        ModelMetadata(config={"model_type": "encodec"}, model_index={})
    )
    assert family == "encodec" and support.default_task == "audio_to_codec_tokens"
    assert set(support.tasks) == {"audio_to_codec_tokens", "codec_tokens_to_audio", "audio_codec"}
    assert describe(ModelMetadata(config={"model_type": "dac"}, model_index={})) is None
