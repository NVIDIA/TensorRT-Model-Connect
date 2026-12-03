# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Olmo 3 identity and default task, discoverable without TensorRT."""

from families.olmo3.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_olmo3_checkpoint_identity_and_default_task() -> None:
    config = {"model_type": "olmo3", "architectures": ["Olmo3ForCausalLM"]}
    support = describe(ModelMetadata(config=config, model_index={}))
    assert support is not None
    assert support.default_task == "text_continuation"
    assert support.tasks == ("text_continuation",)
    assert support.default_precision == "bf16"


def test_architecture_alone_identifies_olmo3() -> None:
    support = describe(
        ModelMetadata(config={"architectures": ["Olmo3ForCausalLM"]}, model_index={})
    )
    assert support is not None and support.default_task == "text_continuation"


def test_other_checkpoints_are_not_olmo3() -> None:
    for config in (
        {"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"]},
        {"model_type": "afmoe", "architectures": ["AfmoeForCausalLM"]},
        {"model_type": "", "architectures": []},
    ):
        assert describe(ModelMetadata(config=config, model_index={})) is None
