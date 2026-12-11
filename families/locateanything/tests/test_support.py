# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.locateanything.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_visual_grounding_and_raw_text_support():
    metadata = ModelMetadata(config={"model_type": "locateanything"}, model_index={})
    support = describe(metadata)
    assert resolve_family(metadata)[0] == "locateanything"
    assert support.default_task == "images_text_to_text"
    assert set(support.tasks) == {"images_text_to_text", "text_continuation", "vision_language_generation"}
    assert describe(ModelMetadata(config={"model_type": "unrelated"}, model_index={})) is None
