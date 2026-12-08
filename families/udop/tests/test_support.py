# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from families.udop.support import describe


def test_claims_conditional_generation():
    metadata = SimpleNamespace(
        config={"model_type": "udop"}, architectures=("UdopForConditionalGeneration",)
    )
    support = describe(metadata)
    assert support.default_task == "images_text_to_text"
    assert support.tasks == ("images_text_to_text",)
    assert support.default_precision == "fp32"


def test_rejects_encoder_only_and_unrelated_architecture():
    assert (
        describe(
            SimpleNamespace(config={"model_type": "udop"}, architectures=("UdopEncoderModel",))
        )
        is None
    )
    assert (
        describe(
            SimpleNamespace(
                config={"model_type": "t5"}, architectures=("UdopForConditionalGeneration",)
            )
        )
        is None
    )
