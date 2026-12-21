# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the family's checkpoint identity without importing a backend."""

import pytest

from families.cohere_compass.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_cohere_compass_resolves_image_to_text():
    support = describe(
        ModelMetadata(
            config={
                "model_type": "cohere_compass",
                "architectures": ["CohereCompassForConditionalGeneration"],
            },
            model_index={},
        )
    )
    assert support is not None
    assert support.default_task == "images_text_to_text"
    assert support.tasks == ("images_text_to_text",)
    assert support.default_precision == "bf16"


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "cohere_compass", "architectures": ["CohereCompassForCausalLM"]},
        {"model_type": "cohere", "architectures": ["CohereCompassForConditionalGeneration"]},
        {"model_type": "cohere_compass"},
    ],
)
def test_rejects_a_different_checkpoint_identity(config):
    assert describe(ModelMetadata(config=config, model_index={})) is None
