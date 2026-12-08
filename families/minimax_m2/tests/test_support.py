# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.minimax_m2.support import describe

CONFIG = json.loads((Path(__file__).parent / "fixtures/config.json").read_text())


def test_published_model_has_one_owner():
    family, support = resolve_family(ModelMetadata(config=CONFIG, model_index={}))
    assert family == "minimax_m2"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "fp32"


@pytest.mark.parametrize("model_type", ["minimax_h3", "minimax_m3_vl", "minimax_music3", "llama"])
def test_unrelated_topologies_are_not_owned(model_type):
    assert describe(ModelMetadata(config={"model_type": model_type}, model_index={})) is None
