# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.deepseek_v32.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_pinned_checkpoint_exposes_owned_task():
    metadata = ModelMetadata({"model_type": "deepseek_v32", "architectures": ["DeepseekV32ForCausalLM"]}, {})
    family, support = resolve_family(metadata)
    assert family == "deepseek_v32"
    assert support.default_task == "text_generation"
    assert support.default_precision == "bf16"
    other = ModelMetadata({"model_type": "bert", "architectures": ["BertModel"]}, {})
    assert describe(other) is None
