# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the released HunyuanDiT Distilled layout from a local snapshot."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path

from .weight_shapes import expected_shapes

IMAGE_SIZE = 1024
LATENT_SIZE = IMAGE_SIZE // 8
BERT_TOKENS = 77
T5_TOKENS = 256

_CONFIGS = {
    "model_index.json": {
        "_class_name": "HunyuanDiTPipeline",
        "transformer": ["diffusers", "HunyuanDiT2DModel"],
        "text_encoder": ["transformers", "BertModel"],
        "text_encoder_2": ["transformers", "T5EncoderModel"],
        "tokenizer": ["transformers", "BertTokenizer"],
        "tokenizer_2": ["transformers", "T5Tokenizer"],
        "vae": ["diffusers", "AutoencoderKL"],
        "scheduler": ["diffusers", "DDPMScheduler"],
        "safety_checker": [None, None],
        "feature_extractor": [None, None],
    },
    "transformer/config.json": {
        "_class_name": "HunyuanDiT2DModel",
        "activation_fn": "gelu-approximate",
        "attention_head_dim": 88,
        "cross_attention_dim": 1024,
        "cross_attention_dim_t5": 2048,
        "hidden_size": 1408,
        "in_channels": 4,
        "learn_sigma": True,
        "mlp_ratio": 4.3637,
        "norm_type": "layer_norm",
        "num_attention_heads": 16,
        "num_layers": 40,
        "patch_size": 2,
        "pooled_projection_dim": 1024,
        "sample_size": 128,
        "text_len": BERT_TOKENS,
        "text_len_t5": T5_TOKENS,
    },
    "text_encoder/config.json": {
        "model_type": "bert",
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "intermediate_size": 4096,
        "layer_norm_eps": 1e-12,
        "hidden_act": "gelu",
        "position_embedding_type": "absolute",
        "vocab_size": 47020,
    },
    "text_encoder_2/config.json": {
        "model_type": "t5",
        "d_model": 2048,
        "d_kv": 64,
        "d_ff": 5120,
        "num_heads": 32,
        "num_layers": 24,
        "relative_attention_num_buckets": 32,
        "relative_attention_max_distance": 128,
        "layer_norm_epsilon": 1e-6,
        "feed_forward_proj": "gated-gelu",
        "vocab_size": 250112,
    },
    "vae/config.json": {
        "_class_name": "AutoencoderKL",
        "act_fn": "silu",
        "block_out_channels": [128, 256, 512, 512],
        "up_block_types": ["UpDecoderBlock2D"] * 4,
        "latent_channels": 4,
        "out_channels": 3,
        "layers_per_block": 2,
        "norm_num_groups": 32,
        "use_post_quant_conv": True,
        "scaling_factor": 0.13025,
        "latents_mean": None,
        "latents_std": None,
        "shift_factor": None,
    },
    "scheduler/scheduler_config.json": {
        "_class_name": "DDPMScheduler",
        "beta_start": 0.00085,
        "beta_end": 0.03,
        "beta_schedule": "scaled_linear",
        "clip_sample": False,
        "num_train_timesteps": 1000,
        "prediction_type": "v_prediction",
        "rescale_betas_zero_snr": False,
        "steps_offset": 1,
        "thresholding": False,
        "timestep_spacing": "leading",
        "trained_betas": None,
        "variance_type": "fixed_small",
    },
}
_COMPONENT_WEIGHTS = {
    "text_encoder": ("model.safetensors",),
    "text_encoder_2": ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"),
    "transformer": ("diffusion_pytorch_model.safetensors",),
    "vae": ("diffusion_pytorch_model.safetensors",),
}


def verify_config(name: str, data: dict, expected: dict) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{name} must contain a JSON object")
    for key, target in expected.items():
        if key not in data or type(data[key]) is not type(target) or data[key] != target:
            raise ValueError(f"{name}: expected {key}={target!r}, got {data.get(key)!r}")


def validate_optional_topology(filename: str, data: dict) -> None:
    if (
        filename == "transformer/config.json"
        and data.get("use_style_cond_and_image_meta_size", True) is not True
    ):
        raise ValueError("HunyuanDiT requires style and image-metadata conditioning")
    if filename == "vae/config.json" and data.get("mid_block_add_attention", True) is not True:
        raise ValueError("HunyuanDiT requires VAE mid-block attention")


def _unique_keys(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate checkpoint configuration key {key!r}")
        data[key] = value
    return data


def validate_snapshot(root: Path) -> None:
    for filename, expected in _CONFIGS.items():
        data = json.loads(
            (root / filename).read_text(encoding="utf-8"), object_pairs_hook=_unique_keys
        )
        verify_config(filename, data, expected)
        validate_optional_topology(filename, data)

    for component, files in _COMPONENT_WEIGHTS.items():
        for filename in files:
            if not (root / component / filename).is_file():
                raise FileNotFoundError(
                    f"Missing {component}/{filename} in the HunyuanDiT snapshot"
                )


class ComponentWeights:
    """Use safetensors' bounded parser and memory mappings for one component."""

    def __init__(self, stack: ExitStack, root: Path, component: str) -> None:
        from safetensors import safe_open

        self._tensors = {}
        for name in _COMPONENT_WEIGHTS[component]:
            reader = stack.enter_context(safe_open(root / component / name, framework="np"))
            for key in reader.keys():
                if key in self._tensors:
                    raise ValueError(f"{component}: duplicate weight {key}")
                self._tensors[key] = reader
        validate_weight_headers(component, self._tensors)

    def __getitem__(self, key: str):
        return self._tensors[key].get_tensor(key)

    def keys(self):
        return self._tensors.keys()


def validate_weight_headers(component, tensors):
    for name, shape in expected_shapes(component).items():
        if name not in tensors:
            raise ValueError(f"{component}: missing weight {name}")
        header = tensors[name].get_slice(name)
        actual = tuple(header.get_shape())
        dtype = header.get_dtype()
        if actual != shape or dtype != "F32":
            raise ValueError(f"{component}/{name}: expected F32 {shape}, got {dtype} {actual}")
