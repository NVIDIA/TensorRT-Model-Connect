# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from families.internvl.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_internvl_selects_both_tasks_for_its_model_types():
    for alias in ("internvl", "internvl3", "internvl_chat"):
        family, support = resolve_family(ModelMetadata(config={"model_type": alias}, model_index={}))
        assert family == "internvl" and support.default_task == "images_text_to_text"
        assert support.tasks == ("images_text_to_text", "text_continuation", "vision_language_generation")
    assert describe(ModelMetadata(config={"model_type": "qwen2"}, model_index={})) is None
