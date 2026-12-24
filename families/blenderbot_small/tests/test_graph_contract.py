# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest


@pytest.mark.trt
@pytest.mark.parametrize(
    ("tower", "expected"),
    [
        ("encoder", ("norm", ("sum", ("prod", "token", "scale"), "position"))),
        ("decoder", ("sum", ("norm", "token"), "position")),
    ],
)
def test_embedding_order(tower, expected):
    pytest.importorskip("tensorrt")
    from families.blenderbot_small.graph import _Graph

    graph = _Graph(None, {"token": "token"}, SimpleNamespace(d_model=4, scale_embedding=True))
    graph.weights = {
        "model.encoder.embed_tokens.weight": "token",
        "model.decoder.embed_tokens.weight": "token",
        f"model.{tower}.embed_positions.weight": "position",
    }
    graph.constant = lambda value, dtype=None: value if isinstance(value, str) else "scale"
    graph.cast = lambda tensor, dtype: tensor
    graph.gather = lambda tensor, _: tensor
    graph.binary = lambda lhs, rhs, op: (str(op).rsplit(".", 1)[-1].lower(), lhs, rhs)
    graph.norm = lambda tensor, _: ("norm", tensor)
    assert graph.embed(None, None, tower) == expected
