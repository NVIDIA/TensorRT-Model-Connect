# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.pp_ocrv5_det.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_mobile_text_detection_exposes_probability_segmentation():
    support = describe(ModelMetadata(config={"model_type": "pp_ocrv5_mobile_det"}, model_index={}))
    assert support.tasks == ("image_to_semantic_segmentation",)
    assert support.default_task == "image_to_semantic_segmentation"


def test_recognition_models_are_not_claimed():
    assert describe(ModelMetadata(config={"model_type": "pp_ocrv5_server_rec"}, model_index={})) is None
