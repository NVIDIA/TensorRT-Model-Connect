# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase


class TokenizerContractTest(TestCase):
    def test_pack_preserves_newline_and_end_of_word_merges(self):
        from families.ctrl.tokenizer_contract import tokenizer_bytes

        with TemporaryDirectory() as folder:
            root = Path(folder)
            vocab = {"<unk>": 0, "a@@": 1, "b": 2, "ab": 3, "\n": 4, "": 5}
            (root / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
            (root / "merges.txt").write_text("#version: 0.1\na b</w>\n", encoding="utf-8")
            packed = json.loads(tokenizer_bytes(root, 6))
            self.assertEqual(packed["vocab"], vocab)
            self.assertEqual(packed["merges"], [["a", "b</w>"]])

    def test_pack_refuses_duplicate_vocabulary_ids(self):
        from families.ctrl.tokenizer_contract import tokenizer_bytes

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "vocab.json").write_text('{"<unk>": 0, "a": 0}', encoding="utf-8")
            (root / "merges.txt").write_text("#version: 0.1\na b</w>\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                tokenizer_bytes(root, 2)

    def test_pack_matches_reference_for_nonpairs_and_repeated_merge_ranks(self):
        from families.ctrl.tokenizer_contract import tokenizer_bytes

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "vocab.json").write_text('{"<unk>": 0, "a": 1}', encoding="utf-8")
            (root / "merges.txt").write_text(
                "#version: 0.1\na b\n  k\nb c\na b\n", encoding="utf-8"
            )
            packed = json.loads(tokenizer_bytes(root, 2))
            self.assertEqual(packed["merges"], [["b", "c"], ["a", "b"]])
