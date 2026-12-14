# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve Zaya checkpoint identity and declared tasks without loading a backend."""

from families.zaya.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_zaya_identity_and_default_task():
    result = describe(
        ModelMetadata(
            config={"model_type": "zaya", "architectures": ["ZayaForCausalLM"]},
            model_index={},
        )
    )
    assert result is not None
    assert result.tasks == ("text_continuation",)
    assert result.default_task == "text_continuation"
    assert result.default_precision == "bf16"


def test_unrelated_architectures_are_not_claimed():
    for cfg in (
        {"model_type": "zamba", "architectures": ["ZambaForCausalLM"]},
        {"model_type": "zamba2", "architectures": ["Zamba2ForCausalLM"]},
        {"model_type": "llama", "architectures": ["LlamaForCausalLM"]},
        {"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]},
    ):
        assert describe(ModelMetadata(config=cfg, model_index={})) is None
