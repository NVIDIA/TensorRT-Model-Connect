# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Float32 rotary tables with Arcee's YaRN scaling."""

import math

import numpy as np

from .config import Config


def rope_tables(config: Config) -> tuple[np.ndarray, np.ndarray]:
    dim = config.head_dim
    channels = np.arange(dim // 2, dtype=np.float32)
    denominators = np.power(np.float32(config.theta), (2 * channels) / dim)
    inverse = np.reciprocal(denominators)
    gain = 1.0
    if (yarn := config.rope) is not None:
        bandwidth = dim / (2 * math.log(config.theta))
        low = math.floor(bandwidth * math.log(yarn.original_context / (math.tau * yarn.beta_fast)))
        high = math.ceil(bandwidth * math.log(yarn.original_context / (math.tau * yarn.beta_slow)))
        low, high = max(low, 0), min(high, dim - 1)
        span = high - low if high != low else 0.001
        ramp = np.clip((channels - low) / span, 0, 1)
        extrapolation = 1 - ramp
        inverse = inverse * extrapolation + np.reciprocal(yarn.factor * denominators) * (
            1 - extrapolation
        )
        gain += 0.1 * math.log(yarn.factor)

    angles = np.arange(config.capacity, dtype=np.float32)[:, None] * inverse
    return np.cos(angles) * gain, np.sin(angles) * gain
