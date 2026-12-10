# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest
from families.minimax_m2.model import validate_config

CONFIG = json.loads((Path(__file__).parent / "fixtures/config.json").read_text())


def test_published_topology_is_accepted():
    validate_config(CONFIG)


@pytest.mark.parametrize(
    "field,value",
    [
        ("qk_norm_type", "per_head"),
        ("hidden_act", "swigluoai"),
        ("num_experts_per_tok", 4),
        ("rotary_dim", 128),
        ("num_hidden_layers", 60),
        ("rope_scaling", {"type": "linear", "factor": 2}),
    ],
)
def test_incompatible_checkpoint_is_rejected(field, value):
    with pytest.raises(ValueError):
        validate_config({**CONFIG, field: value})
