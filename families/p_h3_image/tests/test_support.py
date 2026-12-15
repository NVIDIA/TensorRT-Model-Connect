# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family


def test_p_h3_image_checkpoint_has_one_owner(tmp_path):
    (tmp_path / "modular_model_index.json").write_text(
        '{"_class_name":"PH3ImageModularPipeline"}', encoding="utf-8"
    )
    family, support = resolve_family(load_model_metadata(tmp_path))
    assert family == "p_h3_image"
    assert support.tasks == ("text_to_image",)
    assert support.default_task == "text_to_image"
    assert support.default_precision == "bf16"
