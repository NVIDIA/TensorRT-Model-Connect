# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RWKV checkpoint discovery must work without the engine builder."""

from families.rwkv.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_rwkv_selects_only_text_continuation():
    metadata = ModelMetadata(config={"model_type": "rwkv"}, model_index={})
    support = describe(metadata)
    assert support is not None
    assert support.default_task == "text_continuation"
    assert support.tasks == (support.default_task,)


def test_rwkv_requires_the_model_type():
    for config in ({}, {"model_type": "rwkv_next"}, {"architectures": ["RwkvForCausalLM"]}):
        assert describe(ModelMetadata(config=config, model_index={})) is None
