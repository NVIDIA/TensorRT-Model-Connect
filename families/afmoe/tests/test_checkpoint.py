# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

from families.afmoe.config import AfmoeConfig


class TestCheckpointLayout(unittest.TestCase):
    def test_layout_distinguishes_dense_and_routed_layers(self):
        from families.afmoe.checkpoint import expected_tensors

        config = AfmoeConfig.from_mapping(
            {
                "model_type": "afmoe",
                "num_hidden_layers": 2,
                "num_dense_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "hidden_size": 24,
                "intermediate_size": 48,
                "moe_intermediate_size": 12,
                "num_shared_experts": 2,
                "num_experts": 4,
                "num_experts_per_tok": 2,
            }
        )
        shapes = expected_tensors(config)
        self.assertNotIn("model.layers.0.mlp.expert_bias", shapes)
        self.assertEqual(shapes["model.layers.0.mlp.up_proj.weight"], (48, 24))
        self.assertEqual(shapes["model.layers.1.mlp.expert_bias"], (4,))
        self.assertEqual(shapes["model.layers.1.mlp.router.gate.weight"], (4, 24))
        self.assertEqual(shapes["model.layers.1.mlp.experts.3.down_proj.weight"], (24, 12))
        self.assertEqual(shapes["model.layers.1.mlp.shared_experts.gate_proj.weight"], (24, 24))
        self.assertEqual(shapes["model.layers.1.self_attn.gate_proj.weight"], (32, 24))
        self.assertEqual(shapes["model.layers.1.self_attn.k_proj.weight"], (16, 24))
        self.assertEqual(shapes["model.layers.1.post_mlp_layernorm.weight"], (24,))
