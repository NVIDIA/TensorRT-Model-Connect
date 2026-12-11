# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The checkpoint adapter renames projections without changing values."""

import pytest
from families.easyanimate.checkpoint import convert_state_dict, mapped_key


@pytest.mark.parametrize(
    "source,target",
    [
        ("to_q", "add_q_proj"),
        ("to_k", "add_k_proj"),
        ("to_v", "add_v_proj"),
        ("to_out.0", "to_add_out"),
        ("norm_q", "norm_added_q"),
        ("norm_k", "norm_added_k"),
    ],
)
def test_text_projection_mapping(source, target):
    key = "transformer_blocks.17.attn2." + source + ".weight"
    assert mapped_key(key) == "transformer_blocks.17.attn1." + target + ".weight"
    weight = object()
    converted = convert_state_dict({key: weight, "proj.bias": weight})
    assert all(value is weight for value in converted.values())


def test_duplicate_and_unknown_projections_are_rejected():
    with pytest.raises(ValueError, match="repeats"):
        convert_state_dict({"x.attn2.to_q.weight": 1, "x.attn1.add_q_proj.weight": 2})
    with pytest.raises(ValueError, match="unknown"):
        mapped_key("x.attn2.unknown.weight")
