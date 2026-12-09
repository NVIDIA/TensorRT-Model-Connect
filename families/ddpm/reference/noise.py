# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable seed-to-noise protocol for DDPM reference replay."""

import numpy as np


def gaussian_draws(seed):
    """Independent NumPy realization of the bundle's portable noise-input protocol."""
    random = np.random.RandomState(seed)
    def draw(shape, *, device, dtype, **_):
        import torch
        count = int(np.prod(shape))
        assert count % 2 == 0
        integers = random.randint(0, 2**32, size=(count // 2, 2), dtype=np.uint32).astype(np.float64)
        uniform = (integers + 0.5) / 2**32
        radius = np.sqrt(-2 * np.log(uniform[:, 0]))
        angle = 2 * np.pi * uniform[:, 1]
        values = np.column_stack((radius * np.cos(angle), radius * np.sin(angle))).astype(np.float32)
        return torch.from_numpy(values.reshape(shape)).to(device=device, dtype=dtype)
    return draw
