# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.led.support import describe


def test_led_owner():
    metadata = ModelMetadata(config={"model_type": "led", "architectures": ["LEDForConditionalGeneration"]},
                             model_index={})
    family, support = resolve_family(metadata)
    assert family == "led"
    assert support.default_task == "conditional_text_generation"
    assert support.default_precision == "fp16"
    assert describe(ModelMetadata(config={"model_type": "bart"}, model_index={})) is None
