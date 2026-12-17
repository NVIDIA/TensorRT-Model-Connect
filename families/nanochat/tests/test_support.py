# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.nanochat.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_nanochat_causal_head_has_text_continuation():
    metadata = ModelMetadata(
        config={"model_type": "nanochat", "architectures": ["NanoChatForCausalLM"]},
        model_index={},
    )
    support = describe(metadata)
    assert support is not None
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "bf16"


def test_nanochat_base_head_and_other_types_are_not_claimed():
    for config in (
        {"model_type": "nanochat", "architectures": ["NanoChatModel"]},
        {"model_type": "nanochat"},
        {"model_type": "qwen3", "architectures": ["NanoChatForCausalLM"]},
    ):
        assert describe(ModelMetadata(config=config, model_index={})) is None
