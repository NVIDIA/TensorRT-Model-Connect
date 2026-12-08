# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

from families.squeezebert.config import Config


class TestConfig(unittest.TestCase):
    def test_legacy_checkpoint_defaults(self):
        config = Config.from_dict({"model_type": "squeezebert"})
        self.assertEqual(config.hidden_size, 768)
        self.assertEqual(config.q_groups, 4)
        self.assertEqual(config.output_groups, 4)
        self.assertEqual(config.layer_norm_eps, 1e-12)

    def test_invalid_types_and_groups(self):
        for key, value in [
            ("hidden_size", 768.0),
            ("num_hidden_layers", True),
            ("intermediate_groups", 7),
            ("layer_norm_eps", 1e-100),
            ("hidden_act", "relu"),
            ("embedding_size", 384),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                Config.from_dict({"model_type": "squeezebert", key: value})
