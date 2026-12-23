# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.pp_ocrv5_rec.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_recognition_checkpoint_has_a_meaningful_default():
    support = describe(ModelMetadata(config={"model_type": "pp_ocrv5_server_rec"}, model_index={}))
    assert support.tasks == ("images_text_to_text",)
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "fp16"
    assert {variant.precision for variant in support.variants} == {"fp16", "fp32"}


def test_detection_and_other_backbones_are_not_claimed():
    for name in ("pp_ocrv5_mobile_det", "pp_ocrv6_small_rec", "hgnet_v2"):
        assert describe(ModelMetadata(config={"model_type": name}, model_index={})) is None
