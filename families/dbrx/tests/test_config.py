# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import unittest

from families.dbrx.config import read_config, tensor_shapes


TINY_CONFIG = {
    "model_type": "dbrx",
    "architectures": ["DbrxForCausalLM"],
    "d_model": 24,
    "n_heads": 6,
    "n_layers": 2,
    "max_seq_len": 32768,
    "vocab_size": 100352,
    "tie_word_embeddings": False,
    "num_key_value_heads": 8,
    "attn_config": {
        "kv_n_heads": 2,
        "clip_qkv": 8,
        "rope_theta": 500000,
    },
    "ffn_config": {
        "ffn_act_fn": {"name": "silu"},
        "ffn_hidden_size": 24,
        "moe_num_experts": 16,
        "moe_top_k": 4,
        "moe_normalize_expert_weights": 1.0,
    },
}

GEN_CONFIG = {"eos_token_id": [100257, 100279]}


class DbrxConfigTest(unittest.TestCase):
    def test_tiny_config_uses_attn_kv_heads_and_expected_tensor_shapes(self):
        cfg = read_config(TINY_CONFIG, 256, generation_config=GEN_CONFIG)
        self.assertEqual(cfg.d_model, 24)
        self.assertEqual(cfg.n_heads, 6)
        self.assertEqual(cfg.kv_n_heads, 2)
        self.assertEqual(cfg.head_dim, 4)
        self.assertEqual(cfg.qkv_width, 40)
        self.assertEqual(cfg.rope_theta, 500000.0)
        self.assertEqual(cfg.clip_qkv, 8.0)
        self.assertEqual(cfg.eos_token_ids, (100257, 100279))

        shapes = tensor_shapes(cfg)
        self.assertEqual(len(shapes), 19)
        self.assertEqual(shapes["transformer.wte.weight"], (100352, 24))
        self.assertEqual(shapes["lm_head.weight"], (100352, 24))
        self.assertEqual(shapes["transformer.norm_f.weight"], (24,))
        self.assertEqual(shapes["transformer.blocks.1.norm_attn_norm.attn.Wqkv.weight"], (40, 24))
        self.assertEqual(shapes["transformer.blocks.1.ffn.router.layer.weight"], (16, 24))
        self.assertEqual(shapes["transformer.blocks.1.ffn.experts.mlp.w1"], (384, 24))
        self.assertEqual(shapes["transformer.blocks.1.ffn.experts.mlp.v1"], (384, 24))
        self.assertEqual(shapes["transformer.blocks.1.ffn.experts.mlp.w2"], (384, 24))

    def test_omitted_fields_match_dbrx_defaults(self):
        minimal = {
            "model_type": "dbrx",
            "architectures": ["DbrxForCausalLM"],
            "eos_token_id": 0,
        }
        cfg = read_config(minimal, None)
        self.assertEqual(cfg.d_model, 2048)
        self.assertEqual(cfg.n_heads, 16)
        self.assertEqual(cfg.kv_n_heads, 1)
        self.assertEqual(cfg.head_dim, 128)
        self.assertEqual(cfg.n_layers, 24)
        self.assertEqual(cfg.vocab_size, 32000)
        self.assertEqual(cfg.capacity, 2048)
        self.assertEqual(cfg.ffn_hidden_size, 3584)
        self.assertEqual(cfg.moe_num_experts, 4)
        self.assertEqual(cfg.moe_top_k, 1)
        self.assertEqual(cfg.moe_normalize_expert_weights, 1.0)
        self.assertIsNone(cfg.clip_qkv)
        self.assertEqual(cfg.rope_theta, 10000.0)
        self.assertEqual(cfg.eos_token_ids, (0,))

    def test_explicit_null_and_invalid_values_are_rejected(self):
        mutations = (
            lambda c: c.update(tie_word_embeddings=True),
            lambda c: c.update(tie_word_embeddings=0),
            lambda c: c.update(quantization_config={"quant_method": "fp8"}),
            lambda c: c.update(d_model=25),
            lambda c: c.update(d_model=18),
            lambda c: c.update(attn_config=None),
            lambda c: c["attn_config"].update(kv_n_heads=4),
            lambda c: c["attn_config"].update(clip_qkv=0.0),
            lambda c: c["attn_config"].update(clip_qkv=float("inf")),
            lambda c: c["attn_config"].update(clip_qkv=3.4e38),
            lambda c: c["attn_config"].update(rope_theta=None),
            lambda c: c.update(rope_parameters={"rope_type": "linear", "factor": 2.0}),
            lambda c: c.update(rope_parameters={"rope_type": "default", "rope_theta": 10000.0}),
            lambda c: c.update(ffn_config=None),
            lambda c: c["ffn_config"].update(hidden_size=None),
            lambda c: c["ffn_config"].update(hidden_size=6144),
            lambda c: c["ffn_config"].update(ffn_act_fn={"name": "gelu"}),
            lambda c: c["ffn_config"].update(ffn_act_fn=None),
            lambda c: c["ffn_config"].update(moe_top_k=17),
            lambda c: c["ffn_config"].update(moe_normalize_expert_weights=2.0),
        )
        for mutate in mutations:
            candidate = copy.deepcopy(TINY_CONFIG)
            mutate(candidate)
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                read_config(candidate, 256, generation_config=GEN_CONFIG)

    def test_eos_resolution_and_validation(self):
        # Missing generation_config falls back to tokenizer_eos_id when config lacks eos_token_id.
        cfg = read_config(TINY_CONFIG, 256, tokenizer_eos_id=100257)
        self.assertEqual(cfg.eos_token_ids, (100257,))

        # Higher-priority EOS avoids evaluating a failing tokenizer fallback.
        def _fail_fallback():
            raise ValueError("obsolete tokenizer_config eos_token")

        cfg_gen = read_config(
            TINY_CONFIG, 256, generation_config=GEN_CONFIG, tokenizer_eos_id=_fail_fallback
        )
        self.assertEqual(cfg_gen.eos_token_ids, (100257, 100279))
        cfg_raw = read_config(
            TINY_CONFIG | {"eos_token_id": 100257}, 256, tokenizer_eos_id=_fail_fallback
        )
        self.assertEqual(cfg_raw.eos_token_ids, (100257,))
        with self.assertRaisesRegex(ValueError, "obsolete tokenizer_config"):
            read_config(TINY_CONFIG, 256, tokenizer_eos_id=_fail_fallback)
        # Explicit null in generation_config or config.json is rejected, not treated as absent.
        with self.assertRaises(ValueError):
            read_config(TINY_CONFIG, 256, generation_config={"eos_token_id": None})
        with self.assertRaises(ValueError):
            read_config(TINY_CONFIG | {"eos_token_id": None}, 256, tokenizer_eos_id=100257)
        # Duplicate, empty, oversized (>64), or out-of-range EOS IDs are rejected.
        for bad_eos in ([], [100257, 100257], [100352], [True], [100257.0], list(range(65))):
            with self.subTest(bad_eos=bad_eos), self.assertRaises(ValueError):
                read_config(TINY_CONFIG, 256, generation_config={"eos_token_id": bad_eos})

    def test_capacity_and_precision_bounds(self):
        self.assertEqual(
            read_config(TINY_CONFIG, None, generation_config=GEN_CONFIG).capacity, 4096
        )
        self.assertEqual(
            read_config(TINY_CONFIG, 128, precision="fp32", generation_config=GEN_CONFIG).precision,
            "fp32",
        )
        for length in (0, 1, True, 4097):
            with self.subTest(length=length), self.assertRaises(ValueError):
                read_config(TINY_CONFIG, length, generation_config=GEN_CONFIG)
        with self.assertRaises(ValueError):
            read_config(TINY_CONFIG, 128, precision="fp16", generation_config=GEN_CONFIG)
