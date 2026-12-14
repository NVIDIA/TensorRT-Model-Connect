# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPM-Ant's trained prefix and signed relative-position buckets."""

import numpy as np

from .checkpoint import Config


def relative_buckets(config: Config, capacity: int) -> np.ndarray:
    """Indices for relative positions from -(capacity - 1) through capacity - 1."""
    half = config.position_bias_num_buckets // 2
    exact = half // 2
    offsets = np.arange(1 - capacity, capacity, dtype=np.int32)
    magnitude = np.abs(offsets)
    scaled = np.maximum(exact, magnitude).astype(np.float32) / np.float32(exact)
    denominator = np.log(float(config.position_bias_max_distance) / exact)
    log_buckets = exact + (np.log(scaled) / np.float32(denominator) * (half - exact)).astype(
        np.int32
    )
    bins = np.where(magnitude < exact, magnitude, np.minimum(log_buckets, half - 1))
    return (bins + (offsets > 0) * half).astype(np.int32)
