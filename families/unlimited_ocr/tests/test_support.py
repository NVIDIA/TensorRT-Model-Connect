# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_unlimited_ocr_checkpoint_has_one_owner():
    metadata = ModelMetadata(
        {"model_type": "unlimited_ocr", "architectures": ["UnlimitedOcrForConditionalGeneration"]}, {}
    )
    family, support = resolve_family(metadata)
    assert family == "unlimited_ocr"
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "fp32"
