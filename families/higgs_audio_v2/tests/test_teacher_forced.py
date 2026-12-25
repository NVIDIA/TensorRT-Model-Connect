# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The teacher-forced comparison of the non-exact E2E cases."""

import numpy as np

from families.higgs_audio_v2.tests.teacher_forced import compare, forced_steps


def test_teacher_forced_steps_follow_the_native_delay_pattern():
    bos, eos = [1024] * 8, [1025] * 8
    codes = [bos, [5] + [1024] * 7, [6] * 8, [1025] + [7] * 7, eos]
    steps = list(forced_steps([1, 2, 128013], codes))
    assert [len(ids) for ids, _, _ in steps] == [3, 4, 5, 6, 7]
    assert steps[-1][0][3:] == [128016, 128016, 128016, 128014]
    assert all(length == 3 for _, _, length in steps)
    assert steps[2][1] == [bos, [5] + [1024] * 7]
    logits = np.random.default_rng(0).standard_normal((5, 8, 1026))
    score = compare(logits, logits.copy(), codes)
    assert score["kl_mean"] < 1e-12 and score["top1"] == 1
    # Step 1 codebook 0, step 2 codebooks 0-1 and step 3 codebooks 1-2 are chosen freely.
    assert score["codes"] == 5
    assert compare(logits, logits[..., ::-1], codes)["top1"] < 1
