# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata

from families.afmoe.support import describe


def test_trinity_mini_routes_to_bf16_text_continuation():
    supported = describe(ModelMetadata(config={"model_type": "afmoe"}, model_index={}))
    assert supported is not None
    assert supported.tasks == ("text_continuation",)
    assert supported.default_task == "text_continuation"
    assert supported.default_precision == "bf16"


def test_architecture_only_and_unrelated_identity():
    metadata = ModelMetadata(config={"architectures": ["AfmoeForCausalLM"]}, model_index={})
    assert describe(metadata) is not None

    unrelated = ModelMetadata(config={"model_type": "unrelated"}, model_index={})
    assert describe(unrelated) is None


def test_discovery_and_builder_agree_on_architecture_only_and_conflicting_identity():
    from families.afmoe.config import AfmoeConfig

    config = {"architectures": ["AfmoeForCausalLM"]}
    assert describe(ModelMetadata(config=config, model_index={})) is not None
    assert AfmoeConfig.from_mapping(config).vocab_size == 200192
    config["model_type"] = "unrelated"
    assert describe(ModelMetadata(config=config, model_index={})) is None
