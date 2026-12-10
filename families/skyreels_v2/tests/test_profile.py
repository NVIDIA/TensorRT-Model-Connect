# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shape and checkpoint contract for SkyReels V2 text-to-video."""

import unittest

from families.skyreels_v2.profile import PRODUCTION, Profile


class TestGenerationProfile(unittest.TestCase):
    def test_model_card_shape_uses_31_latent_frames(self):
        self.assertEqual(PRODUCTION.latent_shape, (1, 16, 31, 90, 160))
        self.assertEqual(PRODUCTION.token_count, 111600)

    def test_short_profile_keeps_frame_major_token_geometry(self):
        profile = Profile(width=512, height=288, frames=9)
        self.assertEqual(profile.latent_shape, (1, 16, 3, 36, 64))
        self.assertEqual(profile.token_count, 1728)

    def test_invalid_shapes_raise_before_build(self):
        for sizes in [
            (0, 288, 9),
            (510, 288, 9),
            (512, 287, 9),
            (512, 288, 8),
            (512.0, 288, 9),
            (512, 288, True),
            (1296, 720, 121),
        ]:
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                Profile(*sizes)
