# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.mark.parametrize(
    ("height", "width", "expected"),
    [
        (None, None, (800, 1344)),
        (800, 800, (800, 800)),
        (224, 448, (224, 448)),
        (801, 1344, None),
        (224, None, None),
        (True, 224, None),
        (224, 1376, None),
    ],
)
def test_build_image_shapes(height, width, expected):
    from families.maskformer.config import image_size

    if expected is None:
        with pytest.raises(ValueError, match="image_height and image_width"):
            image_size(height, width)
    else:
        assert image_size(height, width) == expected
