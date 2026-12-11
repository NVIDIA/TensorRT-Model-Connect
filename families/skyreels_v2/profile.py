# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generation geometry of the SkyReels V2 14B text-to-video checkpoint."""

from dataclasses import dataclass


LATENT_CHANNELS = 16
SPATIAL_SCALE = 8
TEMPORAL_SCALE = 4
PATCH_SIZE = (1, 2, 2)
TEXT_LENGTH = 512


@dataclass(frozen=True)
class Profile:
    width: int
    height: int
    frames: int

    def __post_init__(self):
        if any(type(value) is not int for value in (self.width, self.height, self.frames)):
            raise ValueError("SkyReels V2 generation dimensions must be integers")
        if not 16 <= self.width <= 1280 or not 16 <= self.height <= 720:
            raise ValueError("SkyReels V2 requires width 16–1280 and height 16–720")
        if self.width % 16 or self.height % 16:
            raise ValueError("SkyReels V2 requires width and height divisible by 16")
        if not 1 <= self.frames <= 121 or (self.frames - 1) % TEMPORAL_SCALE:
            raise ValueError("SkyReels V2 requires 1–121 frames, with (frames - 1) divisible by 4")

    @property
    def latent_shape(self) -> tuple[int, int, int, int, int]:
        return (
            1,
            LATENT_CHANNELS,
            (self.frames - 1) // TEMPORAL_SCALE + 1,
            self.height // SPATIAL_SCALE,
            self.width // SPATIAL_SCALE,
        )

    @property
    def token_count(self) -> int:
        _, _, frames, height, width = self.latent_shape
        return frames * (height // PATCH_SIZE[1]) * (width // PATCH_SIZE[2])


PRODUCTION = Profile(width=1280, height=720, frames=121)
