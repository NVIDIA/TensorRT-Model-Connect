# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Three-axis, adjacent-pair rotary positions for the LongCat denoiser."""

import numpy as np


def rotary_tables(text_length: int, rows: int, columns: int) -> tuple[np.ndarray, np.ndarray]:
    text_positions = np.arange(text_length)
    text = np.stack((np.zeros_like(text_positions), text_positions, text_positions), axis=-1)

    y, x = np.indices((rows, columns))
    spatial = np.stack((y.ravel(), x.ravel()), axis=-1) + text_length
    generated = np.column_stack((np.ones(rows * columns), spatial))
    condition = np.column_stack((np.full(rows * columns, 2), spatial))
    positions = np.concatenate((text, generated, condition))

    angles = []
    for axis, width in enumerate((16, 56, 56)):
        frequency = 10_000.0 ** (-np.arange(0, width, 2, dtype=np.float64) / width)
        angles.append(positions[:, axis, None] * frequency)
    paired = np.repeat(np.concatenate(angles, axis=-1), 2, axis=-1)
    return np.cos(paired).astype(np.float32)[None, None], np.sin(paired).astype(np.float32)[None, None]
