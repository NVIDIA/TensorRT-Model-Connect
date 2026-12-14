# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.cosmos2_5 import prompt_encoder as encoder


def test_reason_text_keys_select_text_layers_without_vision_or_lm_head():
    shapes = encoder.prompt_shapes()
    assert len(shapes) == 338
    assert shapes["model.embed_tokens.weight"] == (152064, 3584)
    assert shapes["model.layers.27.self_attn.q_proj.weight"] == (3584, 3584)
    assert shapes["model.layers.27.self_attn.k_proj.bias"] == (512,)
    assert shapes["model.layers.27.mlp.down_proj.weight"] == (3584, 18944)
    assert shapes["model.norm.weight"] == (3584,)
    assert "lm_head.weight" not in shapes
    assert not any("visual" in name for name in shapes)


def test_prompt_rotary_uses_identical_axis_positions_for_text_only():
    cosine, sine = encoder.prompt_rotary_tables()
    assert cosine.shape == sine.shape == (1, 1, 512, 128)
    np.testing.assert_allclose(cosine[0, 0, 37, 0], np.cos(37))
    expected = np.sin(37 * (1_000_000 ** (-2 * 16 / 128)))
    np.testing.assert_allclose(sine[0, 0, 37, 16], expected, rtol=1e-6)
    np.testing.assert_array_equal(sine[..., :64], sine[..., 64:])


def test_prompt_index_prevents_shard_resolution_outside_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="Invalid prompt encoder shard"):
        encoder.shard_path(tmp_path, "../escape.safetensors")


def test_prompt_concatenates_post_layer_states_and_final_normalization(monkeypatch):
    class Graph:
        def weight(self, weights, name):
            assert name == "model.norm.weight"
            return weights

        def normalize(self, row, *, weight, round_before_weight):
            assert round_before_weight
            assert weight == "gamma"
            return ("normalized", row)

    def layer(graph, rows, weights, index, rotary):
        assert rows == index
        return index + 1

    monkeypatch.setattr(encoder, "_layer", layer)
    monkeypatch.setattr(encoder, "_standardize", lambda graph, row: ("standardized", row))

    states = encoder._conditioning_states(Graph(), 0, "gamma", None)

    assert states == [("standardized", i) for i in range(1, 28)] + [
        ("standardized", ("normalized", 28))
    ]
