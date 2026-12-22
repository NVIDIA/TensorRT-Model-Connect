# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from families.reformer.reference.inputs import records
from families.reformer.reference.validation import check_continuation_parity


def test_reformer_byte_inputs_and_exact_parity_validator():
    recs = records(6)
    assert len(recs) == 6
    assert all(2 <= tok < 258 for r in recs for tok in r["request"]["token_ids"])
    assert check_continuation_parity({"token_ids": [10, 11]}, {"token_ids": [10, 11]}, {})[0] is True
    assert check_continuation_parity({"token_ids": [10, 12]}, {"token_ids": [10, 11]}, {})[0] is False
