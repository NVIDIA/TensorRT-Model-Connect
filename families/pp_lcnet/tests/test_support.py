# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest

from families.pp_lcnet.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

MODEL = {
    "model_type": "pp_lcnet",
    "scale": 1.0,
    "reduction": 4,
    "hidden_dropout_prob": 0.2,
    "class_expand": 1280,
    "hidden_act": "hardswish",
    "id2label": {"0": "0", "1": "90", "2": "180", "3": "270"},
}


def test_published_config_resolves_without_architectures():
    family, support = resolve_family(ModelMetadata(MODEL, {}))
    assert family == "pp_lcnet"
    assert support.tasks == ("image_to_class_scores",)
    assert support.default_task == "image_to_class_scores"
    assert support.default_precision == "fp32"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("class_expand", 1280.0),
        ("scale", True),
        ("id2label", {"0": "wired", "1": "wireless"}),
        ("stem_stride", 1),
        ("block_configs", [[3, 16, 32, 1, False]]),
        ("architectures", ["PPLCNetBackbone"]),
        ("quantization_config", {}),
    ],
)
def test_rejects_neighboring_or_custom_topologies(key, value):
    config = copy.deepcopy(MODEL)
    config[key] = value
    assert describe(ModelMetadata(config, {})) is None


def test_explicit_default_topology_resolves():
    from families.pp_lcnet.support import STAGES

    config = {**MODEL, "block_configs": [[list(block) for block in stage] for stage in STAGES]}
    support = describe(ModelMetadata(config, {}))
    assert support is not None
    assert support.default_task == "image_to_class_scores"

    config["block_configs"][0][0][-1] = 0
    assert describe(ModelMetadata(config, {})) is None
