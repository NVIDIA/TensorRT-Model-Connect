# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.kosmos2.support import describe


def test_kosmos2_multimodal_owner():
    family, support = resolve_family(
        ModelMetadata(
            config={"model_type": "kosmos-2", "architectures": ["Kosmos2ForConditionalGeneration"]},
            model_index={},
        )
    )
    assert family == "kosmos2" and support.default_task == "vision_language_generation"
    assert describe(ModelMetadata(config={"model_type": "clip"}, model_index={})) is None
