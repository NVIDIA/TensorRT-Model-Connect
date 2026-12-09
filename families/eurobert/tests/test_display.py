# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np

from families.eurobert.tests import test_e2e


def test_join_contiguous_word_pieces_without_joining_separate_entities(monkeypatch, tmp_path):
    encoding = SimpleNamespace(offsets=[(0, 3), (3, 7), (7, 16), (0, 0)])
    tokenizer = SimpleNamespace(encode=lambda text: encoding)
    monkeypatch.setattr(test_e2e, "_tokenizer", lambda path: tokenizer)
    scores = np.array([[0, 2, 1]] * 4)
    result = test_e2e._entities(
        scores, "acetone caffeine", {"0": "O", "1": "B-CHEM", "2": "I-CHEM"}, tmp_path
    )
    assert result == "CHEM: acetone\nCHEM: caffeine"
