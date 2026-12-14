# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest

from families.pp_ocrv6_small_det.support import (
    BACKBONE,
    _BACKBONE_DEFAULTS,
    MODEL,
    PROCESSOR,
    describe,
    validate_processor,
)
from tensorrt_model_connect.model_support import ModelMetadata


def metadata(config):
    return ModelMetadata(config=config, model_index={})


def test_support():
    config = {**MODEL, "backbone_config": BACKBONE}
    support = describe(metadata(config))
    assert support.tasks == ("image_to_boxes",)
    assert support.default_task == "image_to_boxes"


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_type": "pp_ocrv5_server_det"},
        {"architectures": ["PPOCRV6SmallDetModel"]},
        {"quantization_config": {}},
        {"dilated_kernel_size": 7},
        {"reduction": 4.0},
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


def test_explicit_backbone_defaults_match_omitted_defaults():
    implicit = {**MODEL, "backbone_config": BACKBONE}
    explicit = {**MODEL, "backbone_config": {**BACKBONE, **_BACKBONE_DEFAULTS}}
    implicit_support = describe(metadata(implicit))
    assert implicit_support is not None
    assert describe(metadata(explicit)) == implicit_support


@pytest.mark.parametrize("field", MODEL)
def test_rejects_missing_export_topology_field(field):
    config = {**MODEL, "backbone_config": BACKBONE}
    del config[field]
    assert describe(metadata(config)) is None


@pytest.mark.parametrize("field", PROCESSOR)
def test_rejects_missing_export_processor_field(field):
    processor = dict(PROCESSOR)
    del processor[field]
    with pytest.raises(ValueError, match="processor"):
        validate_processor(processor)
