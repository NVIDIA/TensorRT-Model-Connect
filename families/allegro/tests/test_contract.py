# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.mark.parametrize(
    "geometry", [(23, 320, 320), (24, 520, 320), (88, 704, 1280), (88, 720, 1264)]
)
def test_build_geometry_rejects_uncovered_vae_boundaries(geometry):
    from families.allegro.model import latent_shape

    with pytest.raises(ValueError, match="tile"):
        latent_shape(*geometry)


def test_build_geometry_converts_video_to_checkpoint_latents():
    from families.allegro.model import latent_shape

    assert latent_shape(88, 720, 1280) == (1, 4, 22, 90, 160)
    assert latent_shape(24, 320, 320) == (1, 4, 6, 40, 40)
