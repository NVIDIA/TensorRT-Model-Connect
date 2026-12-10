# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from families.mochi.checkpoint import Profile, weight_files


class CheckpointTest(TestCase):
    def test_geometry_matches_mochi_patch_and_causal_decode(self):
        self.assertEqual(Profile(320, 560, 19).latent_shape, (1, 12, 4, 40, 70))
        for shape in ((320, 560, 20), (320, 568, 19), (320, 560, 0), (True, 560, 19)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                Profile(*shape)

    def test_variants_use_only_the_selected_index(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            names = [
                "diffusion_pytorch_model.safetensors",
                "diffusion_pytorch_model.bf16.safetensors",
            ]
            for name in names:
                (root / name).touch()
            self.assertEqual(
                weight_files(root, "diffusion_pytorch_model", "bf16"), [root / names[1]]
            )
            self.assertEqual(weight_files(root, "diffusion_pytorch_model"), [root / names[0]])

    def test_index_rejects_escape_and_missing_shards(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            index = root / "model.safetensors.index.json"
            for filename in ("../outside.safetensors", "missing.safetensors"):
                with self.subTest(filename=filename):
                    index.write_text(json.dumps({"weight_map": {"tensor": filename}}))
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        weight_files(root, "model")


class BuildRequestTest(TestCase):
    def test_only_bf16_native_single_device_requests_select_a_profile(self):
        from types import SimpleNamespace

        from families.mochi.model import DEFAULT_PROFILE, build

        request = {
            "backend": "trt",
            "task": "text_to_video",
            "precision": "bf16",
            "max_batch_size": 1,
            "tensor_parallel_size": 1,
            "context_parallel_size": 1,
            "quantization": None,
            "dynamic_kv_cache": False,
            "fp32_layers": (),
            "mtp_seq_len": None,
            "max_sequence_length": 256,
            "image_height": None,
            "image_width": None,
            "video_num_frames": None,
        }
        self.assertEqual(DEFAULT_PROFILE, Profile(320, 560, 25))
        for key, invalid in (
            ("precision", "fp16"),
            ("tensor_parallel_size", 2),
            ("quantization", "fp8"),
            ("max_sequence_length", 512),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                build(SimpleNamespace(**(request | {key: invalid})), writer=None)


class StoredContractTest(TestCase):
    def test_rejects_wrong_storage_precision_before_build(self):
        import struct

        from families.mochi.checkpoint import SafetensorsDirectory

        with TemporaryDirectory() as temp:
            path = Path(temp) / "model.safetensors"
            header = json.dumps(
                {"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
            ).encode()
            path.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", 1))
            self.assertEqual(SafetensorsDirectory([path], expected_dtype="F32").shape("w"), (1,))
            with self.assertRaisesRegex(ValueError, "unexpected stored dtype"):
                SafetensorsDirectory([path], expected_dtype="BF16")
            with self.assertRaises(FileNotFoundError):
                SafetensorsDirectory([])

    def test_rejects_a_different_flow_schedule(self):
        from families.mochi.checkpoint import validate_scheduler

        with TemporaryDirectory() as temp:
            directory = Path(temp)
            config = directory / "scheduler_config.json"
            base = {
                "_class_name": "FlowMatchEulerDiscreteScheduler",
                "invert_sigmas": True,
                "num_train_timesteps": 1000,
                "shift": 1.0,
                "use_dynamic_shifting": False,
            }
            config.write_text(json.dumps(base))
            validate_scheduler(directory)
            for key in (
                "use_karras_sigmas",
                "use_exponential_sigmas",
                "use_beta_sigmas",
                "stochastic_sampling",
            ):
                with self.subTest(key=key):
                    config.write_text(json.dumps(base | {key: True}))
                    with self.assertRaisesRegex(ValueError, key):
                        validate_scheduler(directory)
