# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest


def trinity_config():
    return {
        "model_type": "afmoe",
        "architectures": ["AfmoeForCausalLM"],
        "vocab_size": 200192,
        "hidden_size": 2048,
        "head_dim": 128,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "num_hidden_layers": 32,
        "num_dense_layers": 2,
        "moe_intermediate_size": 1024,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "num_shared_experts": 1,
        "route_scale": 2.826,
        "mup_enabled": True,
        "sliding_window": 2048,
        "max_position_embeddings": 131072,
    }


class TestConfig(unittest.TestCase):
    def test_trinity_dims_and_local_global_pattern(self):
        from families.afmoe.config import AfmoeConfig

        config = AfmoeConfig.from_mapping(trinity_config())
        self.assertEqual(config.q_width, 4096)
        self.assertEqual(config.kv_width, 512)
        self.assertEqual(config.layer_types, (("sliding_attention",) * 3 + ("full_attention",)) * 8)
        self.assertEqual(config.embedding_scale, 2048**0.5)

    def test_unrepresentable_fields_raise(self):
        from families.afmoe.config import AfmoeConfig

        for key, value in (
            ("head_dim", 127),
            ("num_key_value_heads", 3),
            ("num_experts_per_tok", 129),
            ("num_dense_layers", 2.0),
            ("num_shared_experts", True),
            ("score_func", "softmax"),
            ("route_norm", False),
            ("rms_norm_eps", 1e-80),
            ("rope_theta", float("inf")),
            ("rope_theta", 2**-110),
            ("route_scale", 2**129),
            ("layer_types", None),
            ("tie_word_embeddings", True),
            ("rope_scaling", {"rope_type": "linear", "factor": 2}),
            ("n_group", 2),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                AfmoeConfig.from_mapping(trinity_config() | {key: value})

    def test_explicit_attention_types_are_not_recomputed(self):
        from families.afmoe.config import AfmoeConfig

        layer_types = ["full_attention"] * 30 + ["sliding_attention"] * 2
        config = AfmoeConfig.from_mapping(trinity_config() | {"layer_types": layer_types})
        self.assertEqual(config.layer_types, tuple(layer_types))

    def test_nested_rope_base_takes_precedence(self):
        from families.afmoe.config import AfmoeConfig

        config = trinity_config() | {
            "rope_theta": 10000,
            "rope_parameters": {"rope_type": "default", "rope_theta": 100000},
        }
        self.assertEqual(AfmoeConfig.from_mapping(config).rope_theta, 100000)
        config["rope_parameters"]["rope_type"] = "linear"
        with self.assertRaisesRegex(ValueError, "rope_parameters"):
            AfmoeConfig.from_mapping(config)
