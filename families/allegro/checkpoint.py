# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the exact Allegro checkpoint topology before building engines."""

import json
from pathlib import Path


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate checkpoint JSON key {key!r}")
        result[key] = value
    return result


def _equal(actual, expected):
    if type(actual) is not type(expected):
        return isinstance(expected, float) and type(actual) is int and actual == expected
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _equal(a, b) for a, b in zip(actual, expected, strict=True)
        )
    return actual == expected


def _check_file(root, name, expected):
    with (root / name).open(encoding="utf-8") as handle:
        config = json.load(handle, object_pairs_hook=_unique_object)
    if not isinstance(config, dict):
        raise ValueError(f"Allegro {name} must contain a JSON object")
    for key, value in expected.items():
        if key not in config or not _equal(config[key], value):
            raise ValueError(f"Allegro {name}: expected {key}={value!r}")


def validate_checkpoint(root: Path) -> None:
    _check_file(
        root,
        "model_index.json",
        {
            "_class_name": "AllegroPipeline",
            "text_encoder": ["transformers", "T5EncoderModel"],
            "tokenizer": ["transformers", "T5Tokenizer"],
            "transformer": ["diffusers", "AllegroTransformer3DModel"],
            "vae": ["diffusers", "AutoencoderKLAllegro"],
            "scheduler": ["diffusers", "EulerAncestralDiscreteScheduler"],
        },
    )
    _check_file(
        root,
        "transformer/config.json",
        {
            "_class_name": "AllegroTransformer3DModel",
            "activation_fn": "gelu-approximate",
            "attention_bias": True,
            "attention_head_dim": 96,
            "caption_channels": 4096,
            "cross_attention_dim": 2304,
            "dropout": 0.0,
            "in_channels": 4,
            "out_channels": 4,
            "interpolation_scale_t": 2.2,
            "interpolation_scale_h": 2.0,
            "interpolation_scale_w": 2.0,
            "norm_elementwise_affine": False,
            "norm_eps": 1e-6,
            "norm_type": "ada_norm_single",
            "num_attention_heads": 24,
            "num_layers": 32,
            "patch_size": 2,
            "patch_size_t": 1,
            "sample_frames": 22,
            "sample_height": 90,
            "sample_width": 160,
        },
    )
    _check_file(
        root,
        "text_encoder/config.json",
        {
            "model_type": "t5",
            "vocab_size": 32128,
            "d_model": 4096,
            "d_kv": 64,
            "d_ff": 10240,
            "num_layers": 24,
            "num_heads": 64,
            "feed_forward_proj": "gated-gelu",
            "dense_act_fn": "gelu_new",
            "relative_attention_max_distance": 128,
            "relative_attention_num_buckets": 32,
            "layer_norm_epsilon": 1e-6,
            "pad_token_id": 0,
            "eos_token_id": 1,
        },
    )
    _check_file(
        root,
        "vae/config.json",
        {
            "_class_name": "AutoencoderKLAllegro",
            "latent_channels": 4,
            "out_channels": 3,
            "act_fn": "silu",
            "force_upcast": True,
            "up_block_types": ["AllegroUpBlock3D"] * 4,
            "block_out_channels": [128, 256, 512, 512],
            "layers_per_block": 2,
            "temporal_upsample_blocks": [False, True, True, False],
            "temporal_compression_ratio": 4,
            "sample_size": 320,
            "norm_num_groups": 32,
            "scaling_factor": 0.13,
        },
    )
    _check_file(
        root,
        "scheduler/scheduler_config.json",
        {
            "_class_name": "EulerAncestralDiscreteScheduler",
            "beta_start": 0.0001,
            "beta_end": 0.02,
            "beta_schedule": "linear",
            "num_train_timesteps": 1000,
            "prediction_type": "epsilon",
            "rescale_betas_zero_snr": False,
            "steps_offset": 0,
            "timestep_spacing": "linspace",
            "trained_betas": None,
        },
    )


class SafetensorsDirectory:
    """Open component shards with the official reader and check graph contracts."""

    def __init__(self, root: Path):
        from contextlib import ExitStack

        from safetensors import safe_open

        self._stack = ExitStack()
        self._tensors = {}
        try:
            for path in sorted(root.glob("*.safetensors")):
                shard = self._stack.enter_context(safe_open(path, framework="numpy"))
                for name in shard.keys():
                    if name in self._tensors:
                        raise ValueError(f"Allegro duplicate tensor {name!r} in {root}")
                    self._tensors[name] = (shard, path)
            if not self._tensors:
                raise ValueError(f"Allegro no tensors in {root}")
        except BaseException:
            self.close()
            raise

    def close(self):
        self._stack.close()

    def require_tensors(self, expected, dtype="F32"):
        for name, shape in expected.items():
            tensor = self._tensors[name][0].get_slice(name)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != dtype:
                raise ValueError(f"Allegro {name}: expected {dtype} tensor with shape {shape}")

    def __getitem__(self, name):
        shard, path = self._tensors[name]
        if shard.get_slice(name).get_dtype() == "BF16":
            import ml_dtypes
            import torch
            from safetensors import safe_open

            with safe_open(path, framework="pt") as torch_shard:
                return (
                    torch_shard.get_tensor(name).view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
                )
        return shard.get_tensor(name)
