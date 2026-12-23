# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest

from families.pp_ocrv5_server_det.support import (
    BACKBONE,
    MODEL,
    PROCESSOR,
    describe,
    validate_processor,
)
from tensorrt_model_connect.model_support import ModelMetadata, Variant


def metadata(config):
    return ModelMetadata(config=config, model_index={})


def test_support():
    config = {**MODEL, "backbone_config": BACKBONE}
    support = describe(metadata(config))
    assert support.tasks == ("image_to_boxes",)
    assert support.default_task == "image_to_boxes"
    assert support.default_precision == "fp16"
    assert support.variants == (Variant("fp16"), Variant("fp32"))


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_type": "pp_ocrv6_medium_det"},
        {"architectures": ["PPOCRV5ServerDetModel"]},
        {"quantization_config": {}},
        {"scale_factor_list": [8, 4, 2, 1]},
        {"reduce_factor": 2.0},
        {"id2label": None},
        {"interpolate_mode": "bilinear"},
        {"backbone_config": {**BACKBONE, "use_learnable_affine_block": True}},
        {"backbone_config": {**BACKBONE, "stem_strides": [2, 1, 1, 1, 1]}},
    ],
)
def test_rejects_incompatible_weights_and_geometry(overrides):
    config = deepcopy({**MODEL, "backbone_config": BACKBONE, **overrides})
    assert describe(metadata(config)) is None


def test_rejects_missing_processor_parameters():
    with pytest.raises(ValueError, match="processor"):
        validate_processor({"image_processor_type": "PPOCRV5ServerDetImageProcessor"})


def test_rejects_non_object_config_and_non_boolean_processor_flag():
    assert describe(metadata([])) is None
    with pytest.raises(ValueError, match="processor"):
        validate_processor({**PROCESSOR, "do_resize": 1})


@pytest.mark.parametrize("overrides", [{"size": {"height": 32, "width": 32}}, {"do_pad": True}])
def test_rejects_processor_options_outside_native_contract(overrides):
    with pytest.raises(ValueError, match="processor"):
        validate_processor({**PROCESSOR, **overrides})
