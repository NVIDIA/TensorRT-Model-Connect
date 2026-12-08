# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib

from tensorrt_model_connect.model_support import ModelMetadata


def test_small_owns_only_conditional_generation():
    spec = importlib.util.find_spec("families.blenderbot_small.support")
    assert spec is not None, "BlenderBot Small must declare a family owner"
    describe = importlib.import_module(spec.name).describe
    metadata = ModelMetadata(
        {
            "model_type": "blenderbot-small",
            "architectures": ["BlenderbotSmallForConditionalGeneration"],
        },
        {},
    )
    match = describe(metadata)
    assert match is not None
    assert match.tasks == ("conditional_text_generation",)
    assert match.default_task == "conditional_text_generation"
    assert match.default_precision == "fp32"

    metadata.config["architectures"] = ["BlenderbotSmallForCausalLM"]
    assert describe(metadata) is None
