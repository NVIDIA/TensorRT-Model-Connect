# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.hyperclovax.support import describe


def test_hyperclovax_owner():
    metadata = ModelMetadata(config={"model_type": "hyperclovax", "architectures": ["HyperCLOVAXForCausalLM"]}, model_index={})
    family, support = resolve_family(metadata)
    assert family == "hyperclovax"
    assert support.default_task == "text_continuation"
    assert support.tasks == ("text_continuation", "text_generation")
    assert describe(ModelMetadata(config={"model_type": "llama"}, model_index={})) is None
