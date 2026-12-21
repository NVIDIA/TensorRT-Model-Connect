# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from tensorrt_model_connect.model_support import ModelMetadata, Variant, resolve_family
from families.pvt.support import describe


def test_pvt_classification_owner():
    metadata = ModelMetadata(config={"model_type": "pvt", "architectures": ["PvtForImageClassification"]},
                             model_index={})
    family, support = resolve_family(metadata)
    assert family == "pvt"
    manifest = json.loads((Path(__file__).parent / "manifests/pvt-tiny.json").read_text())
    assert manifest["family"] == family
    assert support.tasks == ("image_to_class_scores",)
    assert support.default_task == manifest["task"] == "image_to_class_scores"
    assert support.default_precision == manifest["precision"] == "fp32"
    assert support.variants == (Variant(precision="fp32"),)
    assert describe(ModelMetadata(config={"model_type": "pvt_v2"}, model_index={})) is None
