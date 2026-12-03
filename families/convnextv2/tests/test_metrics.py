# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from .test_e2e import _logit_cosine


def test_identical_float32_logits_have_unit_cosine():
    # Squaring the rounded float32 norm used to put the cosine above one.
    logits = np.array([1, 1, 4], dtype=np.float32)
    assert _logit_cosine(logits, logits) == 1.0
