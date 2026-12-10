# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
import unittest

from families.prx.config import Profile, validate_request


def request(**overrides):
    settings = dict(
        backend="trt",
        task="text_to_image",
        precision="bf16",
        dynamic_kv_cache=False,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        video_num_frames=None,
        quantization=None,
        fp32_layers=None,
        mtp_seq_len=None,
        image_height=None,
        image_width=None,
        max_sequence_length=None,
    )
    settings.update(overrides)
    return SimpleNamespace(**settings)


class TestProfile(unittest.TestCase):
    def test_defaults_are_from_the_checkpoint_profile(self):
        self.assertEqual(validate_request(request()), Profile("bf16", 1024, 1024, 256))

    def test_spatial_grid_is_in_latent_patches(self):
        profile = validate_request(request(image_height=704, image_width=1440))
        self.assertEqual((profile.latent_height, profile.latent_width), (88, 180))
        self.assertEqual((profile.rows, profile.columns), (44, 90))

    def test_rejects_unsupported_profiles(self):
        for overrides in (
            {"image_height": 0},
            {"image_width": 1081},
            {"max_sequence_length": 0},
            {"max_sequence_length": 257},
            {"tensor_parallel_size": 2},
            {"precision": "fp16"},
            {"quantization": "fp8"},
            {"task": "images_text_to_image"},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                validate_request(request(**overrides))
