# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

from families.seed_oss.config import read_config, tensor_shapes


CONFIG = {
    "model_type": "seed_oss",
    "architectures": ["SeedOssForCausalLM"],
    "hidden_size": 5120,
    "intermediate_size": 27648,
    "num_attention_heads": 80,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "num_hidden_layers": 64,
    "vocab_size": 155136,
    "max_position_embeddings": 524288,
    "eos_token_id": 2,
    "rope_theta": 10000000.0,
}


class SeedOssConfigTest(unittest.TestCase):
    def test_query_width_is_independent_of_hidden_width(self):
        cfg = read_config(CONFIG, 4096)
        shapes = tensor_shapes(cfg)
        layer = "model.layers.63.self_attn."
        self.assertEqual(shapes[layer + "q_proj.weight"], (10240, 5120))
        self.assertEqual(shapes[layer + "q_proj.bias"], (10240,))
        self.assertEqual(shapes[layer + "k_proj.weight"], (1024, 5120))
        self.assertEqual(shapes[layer + "o_proj.weight"], (5120, 10240))
        self.assertNotIn(layer + "o_proj.bias", shapes)
        self.assertIn("lm_head.weight", shapes)

    def test_reject_incompatible_or_ambiguous_configuration(self):
        for bad in (
            {"attention_bias": 1},
            {"attention_out_bias": True},
            {"head_dim": 127},
            {"num_key_value_heads": 3},
            {"eos_token_id": 155136},
            {"rms_norm_eps": 1e-100},
            {"rope_theta": float("inf")},
            {"rope_scaling": {"rope_type": "linear", "factor": 2.0}},
            {"rope_parameters": None},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                read_config(CONFIG | bad, 4096)

    def test_profile_capacity_is_explicit(self):
        self.assertEqual(read_config(CONFIG, None).capacity, 4096)
        self.assertEqual(read_config(CONFIG, 128).capacity, 128)
        for length in (0, True, 4097):
            with self.subTest(length=length), self.assertRaises(ValueError):
                read_config(CONFIG, length)
