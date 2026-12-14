# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-width, half-rotation RoPE tables for Jais 2."""

import numpy as np

from .config import Config


def rope_tables(config: Config) -> tuple[np.ndarray, np.ndarray]:
    import torch

    dim = config.head_dim
    channels = torch.arange(dim // 2, dtype=torch.float32)
    denominators = config.theta ** ((2 * channels) / dim)
    inverse = 1.0 / denominators
    # Match the reference's float32 power and trig kernels. A frequency ULP
    # propagates into a measurable phase error at the last supported positions.
    angles = torch.arange(config.capacity, dtype=torch.float32)[:, None] * inverse
    return angles.cos().numpy(), angles.sin().numpy()
