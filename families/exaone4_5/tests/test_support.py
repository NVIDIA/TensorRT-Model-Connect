# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

from families.exaone4_5.support import describe


def test_exaone_resolves_to_single_bf16_image_text_owner():
    metadata = ModelMetadata(
        config={"model_type": "exaone4_5", "architectures": ["Exaone4_5_ForConditionalGeneration"]},
        model_index={},
    )
    family, contract = resolve_family(metadata)
    assert family == "exaone4_5"
    assert contract.tasks == ("images_text_to_text",)
    assert contract.default_task == "images_text_to_text"
    assert contract.default_precision == "bf16"


def test_plain_text_exaone_does_not_match_the_vision_family():
    metadata = ModelMetadata(
        config={"model_type": "exaone4", "architectures": ["Exaone4ForCausalLM"]},
        model_index={},
    )
    assert describe(metadata) is None
