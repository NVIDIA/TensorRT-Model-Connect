# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Config and weight inventory checks for the Arcee decoder."""

import unittest

from families.arcee.config import read_config, tensor_shapes


def raw_config():
    return {
        "model_type": "arcee",
        "architectures": ["ArceeForCausalLM"],
        "hidden_size": 2560,
        "intermediate_size": 18432,
        "num_hidden_layers": 36,
        "num_attention_heads": 20,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "vocab_size": 128005,
        "max_position_embeddings": 65536,
        "bos_token_id": 128000,
        "eos_token_id": 128003,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "type": "yarn",
            "rope_type": "yarn",
            "factor": 20.0,
            "original_max_position_embeddings": 4096,
            "mscale": 1.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        },
    }


class TestArceeConfig(unittest.TestCase):
    def test_bias_free_relu_squared_inventory(self):
        config = read_config(raw_config(), 4096)
        weights = tensor_shapes(config)
        self.assertEqual(config.bos, 128000)
        self.assertEqual(config.eos, 128003)
        self.assertEqual(config.rope.factor, 20.0)
        self.assertEqual(config.capacity, 4096)
        self.assertEqual(len(weights), 36 * 8 + 3)
        self.assertEqual(weights["model.layers.0.mlp.up_proj.weight"], (18432, 2560))
        self.assertEqual(weights["model.layers.0.self_attn.k_proj.weight"], (512, 2560))
        self.assertNotIn("model.layers.0.mlp.gate_proj.weight", weights)
        self.assertNotIn("model.layers.0.self_attn.q_proj.bias", weights)

    def test_shape_and_mode_errors(self):
        for key, value in (
            ("hidden_act", "silu"),
            ("num_key_value_heads", 3),
            ("head_dim", 127),
            ("hidden_size", 2560.0),
            ("tie_word_embeddings", True),
            ("attention_bias", True),
        ):
            with self.subTest(key=key):
                raw = raw_config()
                raw[key] = value
                with self.assertRaises(ValueError):
                    read_config(raw, 4096)
        raw = raw_config()
        raw["rope_scaling"]["type"] = "default"
        with self.assertRaises(ValueError):
            read_config(raw, 4096)

    def test_missing_head_dimensions_follow_reference_defaults(self):
        raw = raw_config()
        del raw["head_dim"], raw["num_key_value_heads"], raw["rope_scaling"]
        config = read_config(raw, 4096)
        self.assertEqual(config.head_dim, 128)
        self.assertEqual(config.kv_heads, 20)
        self.assertIsNone(config.rope)

    def test_yarn_requires_factor_but_accepts_explicit_context_ratio(self):
        raw = raw_config()
        raw["rope_scaling"]["factor"] = None
        self.assertEqual(read_config(raw, 512).rope.factor, 16)
        del raw["rope_scaling"]["factor"]
        with self.assertRaisesRegex(ValueError, "factor"):
            read_config(raw, 512)

    def test_null_rotary_aliases_match_omission(self):
        raw = raw_config()
        raw["rope_scaling"] = None
        self.assertIsNone(read_config(raw, 512).rope)
        raw["rope_parameters"] = None
        self.assertIsNone(read_config(raw, 512).rope)
        raw["rope_scaling"] = raw_config()["rope_scaling"]
        self.assertEqual(read_config(raw, 512).rope.factor, 20.0)
        raw["rope_parameters"] = []
        with self.assertRaises(ValueError):
            read_config(raw, 512)
