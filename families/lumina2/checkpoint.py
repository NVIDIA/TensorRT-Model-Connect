# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration and unquantized weight loading for Lumina 2."""

import json
from pathlib import Path

import numpy as np
from safetensors import safe_open


def _unique_object(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"duplicate configuration key: {key}")
        obj[key] = value
    return obj


def _object(path):
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain an object")
    return value


def _same(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _same(a, b) for a, b in zip(value, expected, strict=True)
        )
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            _same(value[key], expected[key]) for key in expected
        )
    return value == expected


def _require(root: Path, relative: str, required, *, defaults=None):
    config = _object(root / relative)
    defaults = defaults or {}
    for field, expected in required.items():
        if not _same(config.get(field, defaults.get(field, object())), expected):
            raise ValueError(f"Lumina 2 requires {relative} {field}={expected!r}")


def validate_configuration(root):
    _require(root, "model_index.json", {
        "_class_name": "Lumina2Pipeline",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "Gemma2Model"],
        "tokenizer": ["transformers", "GemmaTokenizerFast"],
        "transformer": ["diffusers", "Lumina2Transformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
    })
    _require(root, "text_encoder/config.json", {
        "model_type": "gemma2", "hidden_size": 2304, "intermediate_size": 9216,
        "head_dim": 256, "num_hidden_layers": 26, "num_attention_heads": 8,
        "num_key_value_heads": 4, "query_pre_attn_scalar": 256, "vocab_size": 256000,
        "pad_token_id": 0, "bos_token_id": 2, "eos_token_id": 1, "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6, "attn_logit_softcapping": 50.0, "attention_bias": False,
        "hidden_activation": "gelu_pytorch_tanh", "sliding_window": 4096,
        "rope_scaling": None, "max_position_embeddings": 8192,
    }, defaults={
        "rope_scaling": None, "rms_norm_eps": 1e-6, "attention_bias": False,
        "query_pre_attn_scalar": 256, "head_dim": 256, "num_hidden_layers": 26,
        "num_key_value_heads": 4, "vocab_size": 256000, "num_attention_heads": 8,
        "pad_token_id": 0, "bos_token_id": 2, "eos_token_id": 1, "rope_theta": 10000.0,
        "max_position_embeddings": 8192, "attn_logit_softcapping": 50.0, "sliding_window": 4096,
        "hidden_activation": "gelu_pytorch_tanh",
    })
    _require(root, "transformer/config.json", {
        "_class_name": "Lumina2Transformer2DModel",
        "axes_dim_rope": [32, 32, 32], "axes_lens": [300, 512, 512],
        "cap_feat_dim": 2304, "ffn_dim_multiplier": None, "hidden_size": 2304,
        "in_channels": 16, "multiple_of": 256, "norm_eps": 1e-5,
        "num_attention_heads": 24, "num_kv_heads": 8, "num_layers": 26,
        "num_refiner_layers": 2, "out_channels": None, "patch_size": 2,
        "sample_size": 128, "scaling_factor": 1.0,
    }, defaults={
        "axes_dim_rope": [32, 32, 32], "axes_lens": [300, 512, 512],
        "ffn_dim_multiplier": None, "hidden_size": 2304,
        "in_channels": 16, "multiple_of": 256, "norm_eps": 1e-5,
        "num_attention_heads": 24, "num_kv_heads": 8, "num_layers": 26,
        "num_refiner_layers": 2, "out_channels": None, "patch_size": 2,
        "sample_size": 128, "scaling_factor": 1.0,
    })
    _require(root, "vae/config.json", {
        "_class_name": "AutoencoderKL", "act_fn": "silu", "latent_channels": 16,
        "out_channels": 3, "block_out_channels": [128, 256, 512, 512],
        "up_block_types": ["UpDecoderBlock2D"] * 4, "layers_per_block": 2,
        "mid_block_add_attention": True, "norm_num_groups": 32,
        "scaling_factor": 0.3611, "shift_factor": 0.1159, "latents_mean": None,
        "latents_std": None, "use_post_quant_conv": False,
    }, defaults={
        "act_fn": "silu", "out_channels": 3, "mid_block_add_attention": True,
        "norm_num_groups": 32, "latents_mean": None, "latents_std": None,
    })
    _require(root, "scheduler/scheduler_config.json", {
        "_class_name": "FlowMatchEulerDiscreteScheduler", "num_train_timesteps": 1000,
        "shift": 6.0, "use_dynamic_shifting": False, "invert_sigmas": False,
        "use_karras_sigmas": False, "use_exponential_sigmas": False,
        "use_beta_sigmas": False, "shift_terminal": None, "stochastic_sampling": False,
    }, defaults={
        "num_train_timesteps": 1000, "use_dynamic_shifting": False, "invert_sigmas": False,
        "use_karras_sigmas": False, "use_exponential_sigmas": False,
        "use_beta_sigmas": False, "shift_terminal": None, "stochastic_sampling": False,
    })


def build_dimensions(height, width, length):
    height = 1024 if height is None else height
    width = 1024 if width is None else width
    length = 256 if length is None else length
    if any(type(side) is not int or not 16 <= side <= 1024 or side % 16 for side in (height, width)):
        raise ValueError("Lumina 2 image sides must be multiples of 16 in [16, 1024]")
    if type(length) is not int or not 1 <= length <= 256:
        raise ValueError("Lumina 2 sequence length must be in [1, 256]")
    return height, width, length


class ComponentWeights:
    """Lazily read one safetensors component using its canonical filename or shard index."""

    def __init__(self, directory: Path, stem: str):
        self.directory = directory
        self.file = directory / f"{stem}.safetensors"
        index = directory / f"{stem}.safetensors.index.json"
        self.weight_map: dict[str, str] | None = None
        if index.is_file():
            mapping = _object(index).get("weight_map")
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError("safetensors shard index must contain a nonempty weight map")
            for shard in mapping.values():
                if (
                    not isinstance(shard, str) or Path(shard).name != shard or
                    "\\" in shard or "\x00" in shard or not shard.endswith(".safetensors")
                ):
                    raise ValueError(f"invalid safetensors shard filename {shard!r}")
            self.weight_map = mapping
        elif not self.file.is_file():
            raise FileNotFoundError(self.file)

    def _path(self, name: str) -> Path:
        if self.weight_map is None:
            return self.file
        if name not in self.weight_map:
            raise ValueError(f"{self.directory.name} shard index is missing {name}")
        return self.directory / self.weight_map[name]

    def validate(self, expected: dict[str, tuple[int, ...]]) -> None:
        """Check all TensorRT weight shapes and types using only safetensors metadata."""
        grouped: dict[Path, list[tuple[str, tuple[int, ...]]]] = {}
        for name, shape in expected.items():
            grouped.setdefault(self._path(name), []).append((name, shape))
        for path, entries in grouped.items():
            with safe_open(path, framework="numpy") as file:
                keys = set(file.keys())
                for name, shape in entries:
                    if name not in keys:
                        raise ValueError(f"{path.name} is missing {name}")
                    tensor = file.get_slice(name)
                    if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != "F32":
                        raise ValueError(f"{name} must have FP32 shape {shape}")

    def __getitem__(self, name: str) -> np.ndarray:
        path = self._path(name)
        with safe_open(path, framework="numpy") as file:
            tensor = file.get_tensor(name)
        if tensor.dtype != np.float32:
            raise ValueError(f"{name} must use unquantized FP32 weights")
        return tensor
