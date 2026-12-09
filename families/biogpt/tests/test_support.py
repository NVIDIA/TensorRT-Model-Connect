# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.biogpt.support import describe


def test_biogpt_owner_and_task():
    metadata = ModelMetadata(
        config={"model_type": "biogpt", "architectures": ["BioGptForCausalLM"]}, model_index={}
    )
    family, support = resolve_family(metadata)
    assert family == "biogpt"
    assert support.default_task == "text_continuation"
    assert "text_generation" in support.tasks
    assert describe(ModelMetadata(config={"model_type": "gpt2"}, model_index={})) is None
