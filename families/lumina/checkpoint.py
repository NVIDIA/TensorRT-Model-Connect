# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and read the Lumina-Next checkpoint components."""

import json

IMAGE_SIZE = 1024
LATENT_SIZE = 128
TEXT_LENGTH = 256
TEXT_WIDTH = 2048

TEXT_CONFIG = {
    "model_type": "gemma",
    "architectures": ["GemmaModel"],
    "vocab_size": 256000,
    "hidden_size": TEXT_WIDTH,
    "intermediate_size": 16384,
    "num_attention_heads": 8,
    "num_key_value_heads": 1,
    "head_dim": 256,
    "num_hidden_layers": 18,
    "rope_theta": 10000.0,
    "rope_scaling": None,
    "rms_norm_eps": 1e-6,
    # Transformers 5.2 reads hidden_act. The older checkpoint also carries
    # the retired hidden_activation field.
    "hidden_act": "gelu",
    "hidden_activation": "gelu_pytorch_tanh",
    "attention_bias": False,
    "pad_token_id": 0,
    "bos_token_id": 2,
}
DIT_CONFIG = {
    "_class_name": "LuminaNextDiT2DModel",
    "sample_size": LATENT_SIZE,
    "patch_size": 2,
    "hidden_size": 2304,
    "num_layers": 24,
    "num_attention_heads": 32,
    "num_kv_heads": 8,
    "in_channels": 4,
    "cross_attention_dim": TEXT_WIDTH,
    "norm_eps": 1e-5,
    "learn_sigma": True,
    "qk_norm": True,
    "scaling_factor": 1.0,
    "multiple_of": 256,
    "ffn_dim_multiplier": None,
}
VAE_CONFIG = {
    "_class_name": "AutoencoderKL",
    "sample_size": IMAGE_SIZE,
    "latents_mean": None,
    "latents_std": None,
    "latent_channels": 4,
    "out_channels": 3,
    "norm_num_groups": 32,
    "block_out_channels": [128, 256, 512, 512],
    "up_block_types": ["UpDecoderBlock2D"] * 4,
    "use_post_quant_conv": True,
    "layers_per_block": 2,
    "act_fn": "silu",
    "force_upcast": True,
    "scaling_factor": 0.13025,
    "shift_factor": None,
}


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate JSON field {key!r}")
        fields[key] = value
    return fields


def _matches(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            _matches(value[key], item) for key, item in expected.items()
        )
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _matches(a, b) for a, b in zip(value, expected, strict=True)
        )
    return value == expected


def read_config(path, expected):
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    for field, value in expected.items():
        if field not in data or not _matches(data[field], value):
            raise ValueError(f"{path.parent.name}/{path.name}: expected {field} = {value!r}")
    return data


_SCHEDULER_DEFAULTS = {
    "use_dynamic_shifting": False,
    "use_karras_sigmas": False,
    "use_exponential_sigmas": False,
    "use_beta_sigmas": False,
    "invert_sigmas": False,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
}


def validate_scheduler(path):
    data = read_config(
        path,
        {
            "_class_name": "FlowMatchEulerDiscreteScheduler",
            "num_train_timesteps": 1000,
            "shift": 1.0,
        },
    )
    for field, value in _SCHEDULER_DEFAULTS.items():
        if field in data and not _matches(data[field], value):
            raise ValueError(f"unsupported Lumina-Next scheduler option {field!r}")


def validate_text_encoder(path):
    data = read_config(path, TEXT_CONFIG)
    if data.get("rope_parameters") is not None:
        raise ValueError("nested Gemma rope_parameters are unsupported")
    if data.get("use_bidirectional_attention", False) is not False:
        raise ValueError("Lumina-Next requires causal Gemma text attention")


def validate_snapshot(root):
    index = read_config(
        root / "model_index.json",
        {
            "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            "text_encoder": ["transformers", "GemmaModel"],
            "transformer": ["diffusers", "LuminaNextDiT2DModel"],
            "vae": ["diffusers", "AutoencoderKL"],
        },
    )
    if index.get("_class_name") not in ("LuminaText2ImgPipeline", "LuminaPipeline"):
        raise ValueError("expected a Lumina-Next pipeline")
    if index.get("tokenizer") not in (
        ["transformers", "GemmaTokenizerFast"],
        ["transformers", "GemmaTokenizer"],
    ):
        raise ValueError("expected the Lumina-Next Gemma tokenizer")
    validate_text_encoder(root / "text_encoder/config.json")
    read_config(root / "transformer/config.json", DIT_CONFIG)
    read_config(root / "vae/config.json", VAE_CONFIG)
    validate_scheduler(root / "scheduler/scheduler_config.json")


class ComponentWeights:
    """Read tensors on demand from the component's exact shard layout."""

    def __init__(self, stack, root, component):
        from safetensors import safe_open

        names = (
            ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
            if component == "text_encoder"
            else ("diffusion_pytorch_model.safetensors",)
        )
        self.dtype = "F32" if component == "vae" else "BF16"
        self.files = {}
        for name in names:
            handle = stack.enter_context(safe_open(root / component / name, framework="pt"))
            for key in handle.keys():
                if key in self.files:
                    raise ValueError(f"duplicate {component} weight {key!r}")
                self.files[key] = handle

    def get(self, name, shape):
        if name not in self.files:
            raise ValueError(f"missing checkpoint weight {name!r}")
        handle = self.files[name]
        metadata = handle.get_slice(name)
        if metadata.get_dtype() != self.dtype or tuple(metadata.get_shape()) != tuple(shape):
            raise ValueError(f"{name}: expected {self.dtype} tensor shaped {tuple(shape)}")
        value = handle.get_tensor(name)
        if self.dtype == "BF16":
            import ml_dtypes
            import torch

            return value.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return value.numpy()
