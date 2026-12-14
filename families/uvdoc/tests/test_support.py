# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.uvdoc.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_uvdoc_rectification_has_an_image_edit_default():
    support = describe(ModelMetadata(config={"model_type": "uvdoc"}, model_index={}))
    assert support.tasks == ("images_text_to_image_edit",)
    assert support.default_task == "images_text_to_image_edit"


def test_backbone_and_ocr_recognizers_are_not_claimed():
    for model in ("uvdoc_backbone", "pp_ocrv5_server_rec"):
        assert describe(ModelMetadata(config={"model_type": model}, model_index={})) is None
