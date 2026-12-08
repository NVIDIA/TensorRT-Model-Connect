# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CTRL stores all sine channels before all cosine channels."""

import numpy as np


def positional_encoding(length: int, width: int) -> np.ndarray:
    frequencies = np.arange(0, width, 2, dtype=np.float32) / np.float32(width)
    inverse_rates = np.float32(1) / np.power(np.float32(10000), frequencies)
    angles = np.arange(length, dtype=np.float32)[:, None] * inverse_rates[None, :]
    return np.concatenate((np.sin(angles), np.cos(angles)), axis=1)
