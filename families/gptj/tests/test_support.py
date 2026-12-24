# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.gptj.support import describe


def test_gptj_owner():
    metadata = ModelMetadata(config={"model_type": "gptj", "architectures": ["GPTJForCausalLM"]},
                             model_index={})
    family, support = resolve_family(metadata)
    assert family == "gptj"
    assert support.default_task == "text_continuation"
    assert support.default_precision == "fp16"
    assert describe(ModelMetadata(config={"model_type": "gpt2"}, model_index={})) is None
