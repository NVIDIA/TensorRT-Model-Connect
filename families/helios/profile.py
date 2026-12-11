# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static batch-one build profile for the Helios base checkpoint."""

from dataclasses import dataclass

TASK = "video_text_to_future_video"
FRAME_COUNT = 33
LATENT_FRAMES = 9
LATENT_CHANNELS = 16


@dataclass(frozen=True)
class Profile:
    height: int = 384
    width: int = 640
    text_length: int = 512

    def __post_init__(self):
        height, width = self.height, self.width
        if (
            min(height, width) < 128
            or height % 64 != 0
            or width % 64 != 0
            or height * width > 384 * 640
            or not 2 <= self.text_length <= 512
        ):
            raise ValueError(
                "Helios builds 33 output frames with 64-pixel-aligned dimensions "
                "from 128 pixels per side to 245760 pixels per frame, and 2–512 text tokens"
            )

    @property
    def pixel_shape(self) -> tuple[int, int, int, int, int]:
        return (1, 3, FRAME_COUNT, self.height, self.width)

    @property
    def latent_shape(self) -> tuple[int, int, int, int, int]:
        return (1, LATENT_CHANNELS, LATENT_FRAMES, self.height // 8, self.width // 8)
