# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_command_r_resolves_to_one_fp16_text_continuation_owner():
    family, support = resolve_family(
        ModelMetadata(
            config={"model_type": "cohere", "architectures": ["CohereForCausalLM"]},
            model_index={},
        )
    )
    assert family == "cohere"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "fp16"


def test_cohere2_checkpoints_do_not_resolve_as_cohere():
    from families.cohere.support import describe

    for config in (
        {"model_type": "cohere2", "architectures": ["Cohere2ForCausalLM"]},
        {"model_type": "cohere2_moe", "architectures": ["Cohere2MoeForCausalLM"]},
        {"model_type": "cohere", "architectures": ["CohereForSequenceClassification"]},
    ):
        assert describe(ModelMetadata(config=config, model_index={})) is None
