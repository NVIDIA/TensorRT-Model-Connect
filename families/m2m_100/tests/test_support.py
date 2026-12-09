# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata
from families.m2m_100.support import describe


def test_nllb_builds_a_translation_bundle():
    for model_type in ("m2m100", "m2m_100", "nllb"):
        support = describe(ModelMetadata({"model_type": model_type}, {}))
        assert support.tasks == ("text_translation",)
        assert support.default_task == "text_translation"
    assert describe(ModelMetadata({"model_type": "bart"}, {})) is None
