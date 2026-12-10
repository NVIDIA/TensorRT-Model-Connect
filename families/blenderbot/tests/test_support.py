# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.blenderbot.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_checkpoint_resolves_to_encoder_features():
    family, support = resolve_family(
        ModelMetadata(
            {"model_type": "blenderbot", "architectures": ["BlenderbotForConditionalGeneration"]},
            {},
        )
    )
    assert family == "blenderbot"
    assert support.default_task == "text_to_token_features"
    assert support.default_precision == "fp32"
    assert (
        describe(
            ModelMetadata(
                {
                    "model_type": "blenderbot-small",
                    "architectures": ["BlenderbotSmallForConditionalGeneration"],
                },
                {},
            )
        )
        is None
    )
