# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Float32 rotary tables with Arcee's YaRN scaling."""

import math

import numpy as np

from .config import Config


def rope_tables(config: Config) -> tuple[np.ndarray, np.ndarray]:
    import torch

    dim = config.head_dim
    channels = torch.arange(dim // 2, dtype=torch.float32)
    denominators = config.theta ** ((2 * channels) / dim)
    inverse = 1.0 / denominators
    gain = 1.0
    if (yarn := config.rope) is not None:
        bandwidth = dim / (2 * math.log(config.theta))
        low = math.floor(bandwidth * math.log(yarn.original_context / (math.tau * yarn.beta_fast)))
        high = math.ceil(bandwidth * math.log(yarn.original_context / (math.tau * yarn.beta_slow)))
        low, high = max(low, 0), min(high, dim - 1)
        span = high - low if high != low else 0.001
        ramp = ((channels - low) / span).clamp(0, 1)
        extrapolation = 1 - ramp
        inverse = inverse * extrapolation + (1.0 / (yarn.factor * denominators)) * (
            1 - extrapolation
        )
        gain += 0.1 * math.log(yarn.factor)

    # Match the reference's float32 power and trig kernels. A frequency ULP
    # propagates into a measurable phase error at the last supported positions.
    angles = torch.arange(config.capacity, dtype=torch.float32)[:, None] * inverse
    return (angles.cos() * gain).numpy(), (angles.sin() * gain).numpy()
