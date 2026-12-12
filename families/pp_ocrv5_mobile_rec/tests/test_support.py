# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from families.pp_ocrv5_mobile_rec.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def checkpoint_config():
    return json.loads((Path(__file__).parent / "data" / "latin_config.json").read_text())


def test_recognizes_published_checkpoint_without_architectures():
    support = describe(ModelMetadata(config=checkpoint_config(), model_index={}))
    assert support.default_task == "images_text_to_text"
    assert "image_to_token_features" in support.tasks
    assert support.default_precision == "fp32"


@pytest.mark.parametrize(
    "field,value",
    [("num_attention_heads", 7), ("head_out_channels", 839), ("depth", 2.0), ("qkv_bias", 1)],
)
def test_rejects_a_different_topology(field, value):
    config = checkpoint_config()
    config[field] = value
    assert describe(ModelMetadata(config=config, model_index={})) is None


def test_rejects_coerced_nested_topology():
    config = checkpoint_config()
    config["backbone_config"]["block_configs"][0][0][-1] = 0
    assert describe(ModelMetadata(config=config, model_index={})) is None
