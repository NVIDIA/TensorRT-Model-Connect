# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete-matrix criteria used by ColQwen2 checkpoint and paired-reference qualification."""

import json
from pathlib import Path
from functools import lru_cache

import numpy as np


def compare(actual, expected, *, atol, rtol):
    assert (
        actual["num_vectors"] == expected["num_vectors"] and actual["dim"] == expected["dim"] == 128
    )
    np.testing.assert_allclose(
        actual["data"], expected["data"], atol=atol, rtol=rtol
    )


@lru_cache(maxsize=1)
def thresholds():
    path = Path(__file__).parent / "tests/manifests/colqwen2-v1.0-hf.json"
    return json.loads(path.read_text())["testcases"][0]


def qualification(candidate, reference, gate):
    fields = {"num_vectors", "dim", "data"}
    if not candidate or not reference or not fields <= candidate.keys() or not fields <= reference.keys():
        return None, "both observations must include the complete retrieval matrix"
    try:
        if candidate["num_vectors"] != reference["num_vectors"] or candidate["dim"] != reference["dim"] or candidate["dim"] != 128:
            return False, "retrieval matrix dimensions differ from the 128-wide checkpoint output"
        for side in (candidate, reference):
            values = np.asarray(side["data"], dtype=np.float32)
            if side["num_vectors"] <= 0 or values.size != side["num_vectors"] * side["dim"] or not np.isfinite(values).all():
                return False, "retrieval matrix shape or values are invalid"
        case = thresholds()
        compare(candidate, reference, atol=case["embedding_atol"], rtol=case["embedding_rtol"])
    except (AssertionError, ValueError, TypeError) as ex:
        return False, f"complete retrieval vector comparison failed: {ex}"
    return True, f"{candidate['num_vectors']} rows match the pinned reference"
