# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from families.allegro.tests.reference_checks import (
    SAILBOAT_BOUNDS,
    sailboat_controls,
    sailboat_health,
)


def test_scene_checks_reject_swapped_channels_and_frozen_motion():
    frames = np.empty((8, 64, 120, 3), dtype=np.uint8)
    frames[...] = [19, 91, 210]
    for index, frame in enumerate(frames):
        column = 8 + index * 12
        frame[24:44, column : column + 8] = [211, 53, 43]
    features = sailboat_health(frames)
    assert all(low <= features[name] <= high for name, (low, high) in SAILBOAT_BOUNDS.items())
    controls = sailboat_controls(frames)
    assert controls["RGB-swapped"]["blue_water"] < SAILBOAT_BOUNDS["blue_water"][0]
    assert controls["frozen"]["motion"] == 0
