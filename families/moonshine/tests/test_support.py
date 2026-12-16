# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.moonshine.support import describe


def test_moonshine_owner():
    metadata = ModelMetadata(config={"model_type": "moonshine", "architectures": ["MoonshineForConditionalGeneration"]},
                             model_index={})
    family, support = resolve_family(metadata)
    assert family == "moonshine"
    assert support.default_task == "transcription"
    assert describe(ModelMetadata(config={"model_type": "whisper"}, model_index={})) is None
