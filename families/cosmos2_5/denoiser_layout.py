# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static latent geometry of the Cosmos Transfer2.5 Edge graph."""

from dataclasses import dataclass


PATCH_INPUT_PERMUTATION = (0, 2, 3, 5, 1, 4, 6)
VELOCITY_PERMUTATION = (0, 6, 1, 2, 4, 3, 5)
CONTROL_RESIDUAL_BLOCKS = (0, 7, 14, 21)


@dataclass(frozen=True)
class LatentLayout:
    frames: int
    height: int
    width: int

    def __post_init__(self):
        if (
            not 1 <= self.frames <= 128
            or not 2 <= self.height <= 240
            or not 2 <= self.width <= 240
            or self.height % 2
            or self.width % 2
        ):
            raise ValueError(f"Unsupported Cosmos Transfer2.5 latent shape: {self}")

    @property
    def patch_grid(self) -> tuple[int, int, int]:
        return self.frames, self.height // 2, self.width // 2

    def patch_input(self, channels: int) -> tuple[int, ...]:
        frames, rows, cols = self.patch_grid
        return 1, channels, frames, rows, 2, cols, 2

    def patch_rows(self, channels: int) -> tuple[int, int]:
        frames, rows, cols = self.patch_grid
        return frames * rows * cols, 4 * channels

    @property
    def velocity_rows(self) -> tuple[int, ...]:
        return 1, *self.patch_grid, 2, 2, 16

    @property
    def velocity_shape(self) -> tuple[int, ...]:
        return 1, 16, self.frames, self.height, self.width
