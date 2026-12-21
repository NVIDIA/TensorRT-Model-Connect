# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata
from families.marian.support import describe


def test_marian_declares_only_encoder_conditioned_generation():
    support = describe(ModelMetadata({"model_type": "marian"}, {}))
    assert support.tasks == ("conditional_text_generation",)
    assert support.default_task == "conditional_text_generation"
    assert describe(ModelMetadata({"model_type": "bart"}, {})) is None
