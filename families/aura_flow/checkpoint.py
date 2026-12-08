# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the AuraFlow Diffusers checkpoint's unquantized components."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors import safe_open


def _object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _require(config: dict, **fields: object) -> None:
    for name, expected in fields.items():
        if config.get(name) != expected:
            raise ValueError(f"unsupported AuraFlow checkpoint field {name}: {config.get(name)!r}")


def _positive_int(config: dict, name: str) -> int:
    value = config[name]
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _positive_float(config: dict, name: str) -> float:
    value = config[name]
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


@dataclass(frozen=True)
class DenoiserConfig:
    patch_size: int
    channels: int
    joint_layers: int
    single_layers: int
    heads: int
    head_dim: int
    context_dim: int
    positions: int

    @property
    def width(self) -> int:
        return self.heads * self.head_dim


@dataclass(frozen=True)
class EncoderConfig:
    width: int
    heads: int
    head_dim: int
    layers: int
    vocabulary: int
    relative_buckets: int
    relative_distance: int
    epsilon: float
    feed_forward: int


@dataclass(frozen=True)
class DecoderConfig:
    channels: int
    groups: int
    block_channels: tuple[int, ...]
    layers_per_block: int
    latent_scale: float

    @property
    def spatial_scale(self) -> int:
        return 2 ** (len(self.block_channels) - 1)


@dataclass(frozen=True)
class Checkpoint:
    denoiser: DenoiserConfig
    encoder: EncoderConfig
    decoder: DecoderConfig
    scheduler_shift: float


def load_checkpoint(root: Path) -> Checkpoint:
    index = _object(root / "model_index.json")
    _require(
        index,
        _class_name="AuraFlowPipeline",
        scheduler=["diffusers", "FlowMatchEulerDiscreteScheduler"],
        text_encoder=["transformers", "UMT5EncoderModel"],
        tokenizer=["transformers", "LlamaTokenizerFast"],
        transformer=["diffusers", "AuraFlowTransformer2DModel"],
        vae=["diffusers", "AutoencoderKL"],
    )

    config = _object(root / "transformer/config.json")
    _require(config, _class_name="AuraFlowTransformer2DModel")
    denoiser = DenoiserConfig(
        *(_positive_int(config, key) for key in (
            "patch_size", "in_channels", "num_mmdit_layers", "num_single_dit_layers", "num_attention_heads",
            "attention_head_dim", "joint_attention_dim", "pos_embed_max_size",
        )),
    )
    _require(config, caption_projection_dim=denoiser.width, out_channels=denoiser.channels)

    config = _object(root / "text_encoder/config.json")
    _require(config, model_type="umt5", feed_forward_proj="gated-gelu", dense_act_fn="gelu_new")
    encoder = EncoderConfig(
        *(_positive_int(config, key) for key in (
            "d_model", "num_heads", "d_kv", "num_layers", "vocab_size",
            "relative_attention_num_buckets", "relative_attention_max_distance",
        )),
        epsilon=_positive_float(config, "layer_norm_epsilon"),
        feed_forward=_positive_int(config, "d_ff"),
    )
    if encoder.width != denoiser.context_dim:
        raise ValueError("UMT5 output width differs from AuraFlow conditioning width")

    config = _object(root / "vae/config.json")
    _require(config, _class_name="AutoencoderKL", act_fn="silu", out_channels=3, use_post_quant_conv=True)
    decoder = DecoderConfig(
        channels=_positive_int(config, "latent_channels"),
        groups=_positive_int(config, "norm_num_groups"),
        block_channels=tuple(config["block_out_channels"]),
        layers_per_block=_positive_int(config, "layers_per_block"),
        latent_scale=_positive_float(config, "scaling_factor"),
    )
    _require(config, up_block_types=["UpDecoderBlock2D"] * len(decoder.block_channels))
    for field in ("shift_factor", "latents_mean", "latents_std"):
        if config.get(field) is not None:
            raise ValueError(f"unsupported AutoencoderKL field {field}")
    if not config.get("mid_block_add_attention", True):
        raise ValueError("AutoencoderKL decoder must have mid-block attention")
    if not decoder.block_channels or any(
        type(channels) is not int or channels <= 0 or channels % decoder.groups for channels in decoder.block_channels
    ):
        raise ValueError("AutoencoderKL decoder channels must be positive multiples of its group count")
    if decoder.spatial_scale != 8:
        raise ValueError("AuraFlow requires an eightfold VAE spatial scale")
    if decoder.channels != denoiser.channels:
        raise ValueError("AuraFlow denoiser channels differ from the VAE latent channels")

    config = _object(root / "scheduler/scheduler_config.json")
    _require(config, _class_name="FlowMatchEulerDiscreteScheduler", num_train_timesteps=1000)
    for field in (
        "use_dynamic_shifting", "invert_sigmas", "stochastic_sampling", "use_karras_sigmas",
        "use_exponential_sigmas", "use_beta_sigmas", "shift_terminal",
    ):
        if config.get(field):
            raise ValueError(f"unsupported FlowMatchEulerDiscreteScheduler field {field}")
    return Checkpoint(denoiser, encoder, decoder, _positive_float(config, "shift"))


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
                if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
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
