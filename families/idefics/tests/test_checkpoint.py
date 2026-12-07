# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path

from families.idefics.checkpoint import CheckpointConfig, CheckpointIndex


def config():
    return {
        "model_type": "idefics",
        "architectures": ["IdeficsForVisionText2Text"],
        "torch_dtype": "bfloat16",
        "hidden_act": "silu",
        "cross_layer_activation_function": "swiglu",
        "qk_layer_norms": True,
        "use_resampler": True,
        "tie_word_embeddings": False,
        "alpha_type": "float",
        "vocab_size": 32000,
        "additional_vocab_size": 3,
        "hidden_size": 8192,
        "intermediate_size": 22016,
        "num_attention_heads": 64,
        "num_hidden_layers": 80,
        "cross_layer_interval": 4,
        "max_sequence_length": 2048,
        "rms_norm_eps": 1e-5,
        "vision_config": {
            "hidden_act": "gelu",
            "image_size": 224,
            "patch_size": 14,
            "embed_dim": 1280,
            "num_attention_heads": 16,
            "num_hidden_layers": 32,
            "intermediate_size": 5120,
        },
        "perceiver_config": {
            "qk_layer_norms_perceiver": True,
            "resampler_depth": 6,
            "resampler_head_dim": 96,
            "resampler_n_heads": 16,
            "resampler_n_latents": 64,
        },
    }


class CheckpointTest(unittest.TestCase):
    def test_reference_dimensions_and_cross_layer_placement(self):
        checkpoint = CheckpointConfig.from_dict(config())
        self.assertEqual(checkpoint.head_dim, 128)
        self.assertEqual(checkpoint.vocab_size, 32003)
        self.assertEqual(checkpoint.vision_tokens, 257)
        self.assertEqual(checkpoint.cross_layer(0), 0)
        self.assertEqual(checkpoint.cross_layer(76), 19)
        self.assertIsNone(checkpoint.cross_layer(77))

    def test_malformed_decoder_and_divisibility_are_rejected(self):
        for key, value in (
            ("tie_word_embeddings", True),
            ("num_hidden_layers", 79),
            ("num_hidden_layers", 80.0),
            ("num_attention_heads", 63),
            ("max_sequence_length", True),
            ("max_sequence_length", 2048.0),
            ("rms_norm_eps", float("nan")),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                CheckpointConfig.from_dict(config() | {key: value})

    def test_index_keeps_output_head_separate_from_embeddings(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights = {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "lm_head.weight": "model-00002-of-00002.safetensors",
            }
            for name in weights.values():
                (root / name).touch()
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
            index = CheckpointIndex.from_directory(root)
            self.assertNotEqual(
                index.shards["model.embed_tokens.weight"], index.shards["lm_head.weight"]
            )

    def test_index_rejects_an_existing_shard_outside_checkpoint_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "checkpoint"
            root.mkdir()
            (root.parent / "outside.safetensors").touch()
            index = root / "model.safetensors.index.json"
            index.write_text('{"weight_map":{"model.norm.weight":"../outside.safetensors"}}')
            with self.assertRaisesRegex(
                ValueError, "Invalid IDEFICS shard for 'model.norm.weight'"
            ):
                CheckpointIndex.from_directory(root)

    def test_index_rejects_duplicate_tensor_keys_with_existing_shards(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "one.safetensors").touch()
            (root / "two.safetensors").touch()
            index = root / "model.safetensors.index.json"
            index.write_text('{"weight_map":{"w":"one.safetensors","w":"two.safetensors"}}')
            with self.assertRaisesRegex(ValueError, "Duplicate IDEFICS JSON key: w"):
                CheckpointIndex.from_directory(root)

    def test_index_rejects_a_missing_shard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = root / "model.safetensors.index.json"
            index.write_text('{"weight_map":{"w":"missing.safetensors"}}')
            with self.assertRaisesRegex(ValueError, r"Missing IDEFICS shard: missing\.safetensors"):
                CheckpointIndex.from_directory(root)

    def test_vision_epsilon_preserves_the_default_and_an_explicit_value(self):
        self.assertEqual(CheckpointConfig.from_dict(config()).vision_epsilon, 1e-5)
        data = config()
        data["vision_config"]["layer_norm_eps"] = 1e-6
        self.assertEqual(CheckpointConfig.from_dict(data).vision_epsilon, 1e-6)

    def test_vision_epsilon_and_runtime_limits_are_checked(self):
        for value in (None, True, "1e-5", float("nan"), -1.0, 1e-200):
            with self.subTest(value=value), self.assertRaises(ValueError):
                data = config()
                data["vision_config"]["layer_norm_eps"] = value
                CheckpointConfig.from_dict(data)
        with self.assertRaises(ValueError):
            CheckpointConfig.from_dict(config() | {"max_sequence_length": 4096})
        with self.assertRaises(ValueError):
            CheckpointConfig.from_dict(config() | {"vocab_size": 32001})
        checkpoint = CheckpointConfig.from_dict(config())
        with self.assertRaises(ValueError):
            checkpoint.capacity(0)

    def test_weight_header_validates_dtype_and_shape(self):
        from families.idefics.checkpoint import validate_weight_header

        checkpoint = CheckpointConfig.from_dict(config())
        shapes = checkpoint.weight_shapes()
        self.assertEqual(
            shapes["model.gated_cross_attn_layers.0.cross_attn.k_proj.weight"], (8192, 1280)
        )
        self.assertEqual(shapes["model.embed_tokens.additional_embedding.weight"], (3, 8192))
        for name, shape in (
            ("model.gated_cross_attn_layers.0.cross_attn.k_proj.weight", (8192, 8192)),
            ("model.embed_tokens.additional_embedding.weight", (3, 8191)),
        ):
            with self.subTest(name=name):
                validate_weight_header(name, shapes[name], shapes[name], "BF16")
                with self.assertRaisesRegex(ValueError, "Expected BF16 IDEFICS tensor"):
                    validate_weight_header(name, shapes[name], shape, "BF16")
                with self.assertRaisesRegex(ValueError, "got F32"):
                    validate_weight_header(name, shapes[name], shapes[name], "F32")
