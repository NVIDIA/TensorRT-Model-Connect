# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest


class CheckpointTest(unittest.TestCase):
    def test_ctrl_dimensions_and_tied_head(self):
        from families.ctrl.config import parse_config
        from families.ctrl.weights import expected_shapes

        config = parse_config(
            {
                "model_type": "ctrl",
                "vocab_size": 13,
                "n_embd": 8,
                "n_head": 2,
                "dff": 21,
                "n_layer": 1,
                "n_positions": 11,
            },
            None,
        )
        self.assertEqual(config.head_dim, 4)
        shapes = expected_shapes(config)
        self.assertEqual(shapes["transformer.h.0.ffn.0.weight"], (21, 8))
        self.assertEqual(shapes["transformer.h.0.multi_head_attention.Wq.weight"], (8, 8))
        self.assertEqual(shapes["lm_head.weight"], (13, 8))
        self.assertEqual(shapes["lm_head.bias"], (13,))
        self.assertEqual(shapes["transformer.layernorm.weight"], (8,))

    def test_checkpoint_architecture_must_be_causal_and_width_must_be_even(self):
        from families.ctrl.config import parse_config

        for invalid in (
            {"architectures": ["CTRLForSequenceClassification"]},
            {"n_embd": 15, "n_head": 3},
            {"tie_word_embeddings": False},
            {"n_positions": True},
            {"pruned_heads": {"0": [0]}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_config({"model_type": "ctrl", **invalid}, None)

    def test_sinusoidal_channels_are_grouped(self):
        from families.ctrl.positions import positional_encoding

        result = positional_encoding(2, 4)
        self.assertEqual(result.shape, (2, 4))
        self.assertEqual(result[0].tolist(), [0.0, 0.0, 1.0, 1.0])
        self.assertAlmostEqual(float(result[1, 1]), 0.00999983, places=7)


def test_restricted_loader_checks_tied_head_and_finite_weights(tmp_path):
    import pytest
    import torch

    from families.ctrl.config import parse_config
    from families.ctrl.weights import expected_shapes, load_weights

    config = parse_config(
        {
            "model_type": "ctrl",
            "vocab_size": 13,
            "n_embd": 8,
            "n_head": 2,
            "dff": 21,
            "n_layer": 1,
        },
        None,
    )
    state = {key: torch.zeros(shape) for key, shape in expected_shapes(config).items()}
    checkpoint = tmp_path / "pytorch_model.bin"

    state["lm_head.weight"][0, 0] = 1
    torch.save(state, checkpoint)
    with pytest.raises(ValueError, match="tied input embedding"):
        load_weights(tmp_path, config)

    state["lm_head.weight"] = state["transformer.w.weight"]
    state["lm_head.bias"][0] = float("inf")
    torch.save(state, checkpoint)
    with pytest.raises(ValueError, match="non-finite"):
        load_weights(tmp_path, config)

    state["lm_head.bias"].zero_()
    q = "transformer.h.0.multi_head_attention.Wq.weight"
    state[q] = torch.arange(64, dtype=torch.float32).reshape(8, 8).T
    assert not state[q].is_contiguous()
    torch.save(state, checkpoint)
    loaded = load_weights(tmp_path, config)
    assert loaded["transformer.w.weight"].shape == (13, 8)
    assert "lm_head.weight" not in loaded
    assert loaded[q][1, 0] == 1.0
    assert loaded[q][0, 1] == 8.0
