# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from families.cpmant.checkpoint import Config
from families.cpmant.positions import relative_buckets
from families.cpmant.tests.test_checkpoint import CONFIG


def test_signed_exact_and_saturated_buckets():
    config = Config.from_dict(CONFIG)
    offsets = np.array([-31, -16, -3, -2, -1, 0, 1, 2, 3, 16, 31])
    np.testing.assert_array_equal(
        relative_buckets(config, 32)[31 + offsets],
        [3, 3, 2, 2, 1, 0, 5, 6, 6, 7, 7],
    )
