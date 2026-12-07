# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata

from families.instructblip.support import describe


def test_support_requires_instructblip_t5():
    metadata = ModelMetadata(config={"model_type": "instructblip", "text_config": {"model_type": "t5"}}, model_index={})
    support = describe(metadata)
    assert support.default_task == "vision_language_generation"
    assert support.tasks == ("vision_language_generation",)
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(config={"model_type": "instructblip", "text_config": {"model_type": "opt"}}, model_index={})) is None
    for config in (
        {"model_type": "t5", "text_config": {"model_type": "t5"}},
        {"model_type": "instructblip", "text_config": None},
        {"model_type": "InstructBLIP", "text_config": {"model_type": "t5"}},
    ):
        assert describe(ModelMetadata(config=config, model_index={})) is None
