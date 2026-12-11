# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify model-specific safetensors schemas before graph construction."""

import unittest

from families.skyreels_v2.weights import dit_shapes, text_shapes


class TestWeightSchema(unittest.TestCase):
    def test_denoiser_weights_use_full_width_qk_norm_and_temporal_patch_one(self):
        shapes = dit_shapes()
        self.assertEqual(len(shapes), 1095)
        self.assertEqual(shapes["patch_embedding.weight"], (5120, 16, 1, 2, 2))
        self.assertEqual(shapes["blocks.39.attn2.norm_k.weight"], (5120,))
        self.assertEqual(shapes["blocks.0.ffn.net.2.weight"], (5120, 13824))
        self.assertEqual(shapes["proj_out.weight"], (64, 5120))

    def test_umt5_has_one_relative_attention_table_per_layer(self):
        shapes = text_shapes()
        self.assertEqual(len(shapes), 242)
        self.assertEqual(shapes["shared.weight"], (256384, 4096))
        self.assertEqual(
            shapes["encoder.block.23.layer.0.SelfAttention.relative_attention_bias.weight"],
            (32, 64),
        )
        self.assertEqual(shapes["encoder.block.0.layer.1.DenseReluDense.wo.weight"], (4096, 10240))
