# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The teacher-forced comparison of the non-exact E2E cases."""

import numpy as np
import pytest

from families.minicpm3.tests.teacher_forced import compare


def test_teacher_forced_comparison():
    logits = np.random.default_rng(1).standard_normal((3, 10))
    score = compare(logits, logits)
    assert score == {"kl_mean": pytest.approx(0.0, abs=1e-12), "top1": 1.0, "tokens": 3}
    assert compare(logits, logits[:, ::-1])["kl_mean"] > 0
    with pytest.raises(AssertionError, match="not finite"):
        compare(logits, np.full_like(logits, np.nan))
