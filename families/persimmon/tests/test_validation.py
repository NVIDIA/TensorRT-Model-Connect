# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.mark.parametrize(
    ("text", "expected", "matches"),
    [
        (" Paris\n", "Paris", True),
        ("Jupiter,", "Jupiter", True),
        ("JUPITER.", "Jupiter", True),
        ("Jupiter's", "Jupiter", False),
        ("Paris Hilton", "Paris", False),
    ],
)
def test_semantic_answer_requires_the_whole_generated_word(text, expected, matches):
    from families.persimmon.tests.test_e2e import _answer_matches

    assert _answer_matches(text, expected) is matches
