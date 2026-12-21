# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the component configuration and tensor layout of Latte-1."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path

MODEL_INDEX = {
    "_class_name": "LattePipeline",
    "scheduler": ["diffusers", "DDIMScheduler"],
    "text_encoder": ["transformers", "T5EncoderModel"],
    "tokenizer": ["transformers", "T5Tokenizer"],
    "transformer": ["diffusers", "LatteTransformer3DModel"],
    "vae": ["diffusers", "AutoencoderKL"],
}
TRANSFORMER = {
    "_class_name": "LatteTransformer3DModel",
    "activation_fn": "gelu-approximate",
    "attention_bias": True,
    "attention_head_dim": 72,
    "caption_channels": 4096,
    "cross_attention_dim": 1152,
    "dropout": 0.0,
    "in_channels": 4,
    "norm_elementwise_affine": False,
    "norm_eps": 1e-6,
    "norm_type": "ada_norm_single",
    "num_attention_heads": 16,
    "num_embeds_ada_norm": 1000,
    "num_layers": 28,
    "out_channels": 8,
    "patch_size": 2,
    "sample_size": 64,
    "video_length": 16,
}
TEXT_ENCODER = {
    "architectures": ["T5EncoderModel"],
    "d_ff": 10240,
    "d_kv": 64,
    "d_model": 4096,
    "dense_act_fn": "gelu_new",
    "eos_token_id": 1,
    "feed_forward_proj": "gated-gelu",
    "is_gated_act": True,
    "layer_norm_epsilon": 1e-6,
    "model_type": "t5",
    "num_heads": 64,
    "num_layers": 24,
    "pad_token_id": 0,
    "relative_attention_max_distance": 128,
    "relative_attention_num_buckets": 32,
    "vocab_size": 32128,
}
VAE = {
    "_class_name": "AutoencoderKL",
    "act_fn": "silu",
    "block_out_channels": [128, 256, 512, 512],
    "down_block_types": ["DownEncoderBlock2D"] * 4,
    "up_block_types": ["UpDecoderBlock2D"] * 4,
    "in_channels": 3,
    "latent_channels": 4,
    "layers_per_block": 2,
    "norm_num_groups": 32,
    "out_channels": 3,
    "scaling_factor": 0.18215,
    "shift_factor": None,
    "latents_mean": None,
    "latents_std": None,
    "mid_block_add_attention": True,
    "use_post_quant_conv": True,
}
SCHEDULER = {
    "_class_name": "DDIMScheduler",
    "beta_start": 0.0001,
    "beta_end": 0.02,
    "beta_schedule": "linear",
    "clip_sample": False,
    "num_train_timesteps": 1000,
    "prediction_type": "epsilon",
    "rescale_betas_zero_snr": False,
    "set_alpha_to_one": True,
    "steps_offset": 0,
    "thresholding": False,
    "timestep_spacing": "leading",
    "trained_betas": None,
    "variance_type": "fixed_small",
}


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate JSON key {key!r}")
        fields[key] = value
    return fields


def read_config(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def check_fields(actual: dict, expected: dict, component: str, *, defaults=()) -> None:
    for key, target in expected.items():
        if key not in actual and key not in defaults:
            raise ValueError(f"{component}.{key} is required")
        value = actual.get(key, target)
        if type(value) is not type(target) or value != target:
            raise ValueError(f"{component}.{key}: expected {target!r}, got {value!r}")
        if isinstance(target, list) and any(type(a) is not type(b) for a, b in zip(value, target)):
            raise ValueError(f"{component}.{key}: unexpected list item type")


def validate_checkpoint(root: Path) -> None:
    check_fields(read_config(root / "model_index.json"), MODEL_INDEX, "model_index")
    specs = (
        ("transformer", "config.json", TRANSFORMER, ("video_length",)),
        ("text_encoder", "config.json", TEXT_ENCODER, ()),
        (
            "vae",
            "config.json",
            VAE,
            (
                "shift_factor",
                "latents_mean",
                "latents_std",
                "mid_block_add_attention",
                "use_post_quant_conv",
            ),
        ),
        (
            "scheduler",
            "scheduler_config.json",
            SCHEDULER,
            ("rescale_betas_zero_snr", "set_alpha_to_one", "steps_offset", "variance_type"),
        ),
    )
    for component, filename, expected, defaults in specs:
        check_fields(
            read_config(root / component / filename), expected, component, defaults=defaults
        )


def _default_weight_paths(directory: Path) -> list[Path]:
    is_text_encoder = directory.name == "text_encoder"
    filename = "model.safetensors" if is_text_encoder else "diffusion_pytorch_model.safetensors"
    weights = directory / filename
    index = directory / f"{filename}.index.json"
    has_index = index.is_file()
    # Transformers prefers the single file. Diffusers prefers the index.
    if weights.is_file() and (is_text_encoder or not has_index):
        return [weights]
    if not has_index:
        raise FileNotFoundError(f"{directory.name}: expected {weights.name} or {index.name}")

    mapping = read_config(index).get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"{index.name}: missing or empty weight_map")
    shard_names = set()
    for shard in mapping.values():
        if (
            not isinstance(shard, str)
            or not shard.endswith(".safetensors")
            or "/" in shard
            or "\\" in shard
            or "\x00" in shard
        ):
            raise ValueError(f"{index.name}: invalid safetensors shard {shard!r}")
        shard_names.add(shard)
    return [directory / shard for shard in sorted(shard_names)]


class Weights:
    """Use safetensors' validated lazy views to check shapes before reading data."""

    def __init__(self, stack: ExitStack, directory: Path, expected: dict) -> None:
        from safetensors import safe_open

        self.readers = {}
        for path in _default_weight_paths(directory):
            reader = stack.enter_context(safe_open(path, framework="np"))
            for name in reader.keys():
                if name in self.readers:
                    raise ValueError(f"{directory.name}: duplicate weight {name}")
                self.readers[name] = reader
        for name, shape in expected.items():
            if name not in self.readers:
                raise ValueError(f"{directory.name}: missing weight {name}")
            view = self.readers[name].get_slice(name)
            if tuple(view.get_shape()) != shape or view.get_dtype() != "F32":
                raise ValueError(f"{directory.name}: {name} must be FP32 with shape {shape}")

    def __getitem__(self, name):
        return self.readers[name].get_tensor(name)
