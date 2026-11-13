# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.higgs_audio_v2.support import describe


def test_higgs_audio_v2_owner():
    family, support = resolve_family(
        ModelMetadata(config={"model_type": "higgs_audio_v2"}, model_index={})
    )
    assert family == "higgs_audio_v2" and support.default_task == "audio_generation"
    assert describe(ModelMetadata(config={"model_type": "dac"}, model_index={})) is None
