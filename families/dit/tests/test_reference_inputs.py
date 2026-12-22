# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from families.dit.reference.inputs import CASES, records


def test_dit_reference_inputs_replace_flat_jellyfish_seed_and_keep_six_cases():
    assert len(CASES) == 6
    assert ("jellyfish", 107) not in CASES
    assert ("macaw", 107) in CASES
    recs = records(6)
    assert len(recs) == 6
    assert len({r["id"] for r in recs}) == 6
