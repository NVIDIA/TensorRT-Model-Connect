# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.florence2.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


@pytest.fixture
def florence2_base_config():
    return {
        "model_type": "florence2",
        "architectures": ["Florence2ForConditionalGeneration"],
        "text_config": {"d_model": 768, "encoder_layers": 6, "decoder_layers": 6},
        "vision_config": {"model_type": "davit", "depths": [1, 1, 9, 1]},
    }


def test_florence2_base_checkpoint_has_one_owner(florence2_base_config):
    family, support = resolve_family(ModelMetadata(florence2_base_config, {}))
    assert family == "florence2"
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "fp16"


@pytest.mark.parametrize("invalid", [{"text_config": None}, {"vision_config": []}])
def test_florence2_declines_nonobject_subconfig(florence2_base_config, invalid):
    assert describe(ModelMetadata({**florence2_base_config, **invalid}, {})) is None
