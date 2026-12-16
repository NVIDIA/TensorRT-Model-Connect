# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.dia.support import describe


def test_dia_owner():
    family, support = resolve_family(ModelMetadata(config={"model_type": "dia"}, model_index={}))
    assert family == "dia" and support.default_task == "text_to_speech"
    assert support.tasks == ("text_to_speech", "audio_generation")
    assert describe(ModelMetadata(config={"model_type": "dac"}, model_index={})) is None
