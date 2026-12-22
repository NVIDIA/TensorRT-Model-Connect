# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from families.kandinsky_s2v.reference.inputs import records


def test_kandinsky_s2v_inputs_stay_within_clip_vocab_and_77_length():
    recs = records(20)
    assert len(recs) == 20
    assert max(len(r["request"]["token_ids"]) for r in recs) == 77
    assert all(0 <= t < 49408 for r in recs for t in r["request"]["token_ids"])
