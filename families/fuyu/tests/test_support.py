# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_hub_checkpoint_resolves_to_images_text_to_text():
    metadata = ModelMetadata(config={"model_type": "fuyu", "architectures": ["FuyuForCausalLM"]}, model_index={})
    name, support = resolve_family(metadata)
    assert name == "fuyu"
    assert support.default_task == "images_text_to_text"
    assert support.tasks == ("images_text_to_text",)
    assert support.default_precision == "bf16"
