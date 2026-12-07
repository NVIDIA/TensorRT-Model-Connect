# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.olmoe.support import describe


def test_olmoe_owner():
    metadata = ModelMetadata(config={"model_type": "olmoe", "architectures": ["OlmoeForCausalLM"]},
                             model_index={})
    family, support = resolve_family(metadata)
    assert family == "olmoe"
    assert support.default_task == "text_generation"
    assert describe(ModelMetadata(config={"model_type": "olmo"}, model_index={})) is None
