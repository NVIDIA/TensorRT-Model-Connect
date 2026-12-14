# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.qianfan_ocr.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_qianfan_ocr_default_task():
    support = describe(ModelMetadata(config={"model_type": "qianfan_ocr"}, model_index={}))
    assert support is not None
    assert support.tasks == ("images_text_to_text",)
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "bf16"


def test_resolves_published_architecture():
    support = describe(ModelMetadata(
        config={"architectures": ["QianfanOCRForConditionalGeneration"]}, model_index={}))
    assert support is not None
    assert support.default_task == "images_text_to_text"


def test_does_not_claim_the_vision_backbone_or_internvl():
    for model_type in ("qianfan_ocr_vision", "internvl", "qwen3"):
        assert describe(ModelMetadata(config={"model_type": model_type}, model_index={})) is None
