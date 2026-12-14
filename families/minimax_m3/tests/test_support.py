# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import pytest
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.minimax_m3.support import describe


def test_published_checkpoint_has_one_owner():
    config = json.loads((Path(__file__).parent / "fixtures/config.json").read_text())
    family, support = resolve_family(ModelMetadata(config=config, model_index={}))
    assert family == "minimax_m3"
    assert support.default_task == "text_continuation"
    assert support.tasks == ("text_continuation",)
    assert support.default_precision == "bf16"


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "minimax_music3"},
        {"model_type": "minimax_h3"},
        {"model_type": "minimax_m2"},
        {"architectures": ["LlamaForCausalLM"]},
        {},
    ],
)
def test_unrelated_model_metadata_is_not_owned(config):
    assert describe(ModelMetadata(config=config, model_index={})) is None
