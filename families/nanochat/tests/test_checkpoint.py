# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pickle
import unittest

from families.nanochat.checkpoint import Config, parse_tokenizer


class CheckpointContract(unittest.TestCase):
    def test_checkpoint_config_rejects_boolean_sequence_length(self):
        with self.assertRaisesRegex(ValueError, "sequence_len"):
            Config.from_json(b'{"sequence_len":true}')

    def test_tokenizer_does_not_invoke_unexpected_pickle_globals(self):
        with self.assertRaisesRegex(ValueError, "tokenizer pickle"):
            parse_tokenizer(pickle.dumps(str))
