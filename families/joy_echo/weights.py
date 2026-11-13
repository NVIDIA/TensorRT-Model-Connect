# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict component ownership of the merged Echo 1.5 BF16 release."""

import json
from pathlib import Path
import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open


def component_mapping(component, keys):
    from diffusers.loaders.single_file_utils import (
        convert_ltx2_transformer_to_diffusers,
        convert_ltx2_vae_to_diffusers,
        convert_ltx2_audio_vae_to_diffusers,
    )

    raw = {key: key for key in keys if key.startswith(component + ".")}
    if component == "transformer":
        raw = {key: key for key in keys if key.startswith("model.diffusion_model.")}
        mapped = convert_ltx2_transformer_to_diffusers(raw)
        return {
            k.replace("audio_prompt_adaln_single.", "audio_prompt_adaln.").replace(
                "prompt_adaln_single.", "prompt_adaln."
            ): v
            for k, v in mapped.items()
        }
    if component == "vae":
        mapped = convert_ltx2_vae_to_diffusers(raw)
        return {
            k.replace(
                "decoder.up_blocks.7.conv.", "decoder.up_blocks.3.upsamplers.0.conv."
            ).replace("decoder.up_blocks.8.resnets.", "decoder.up_blocks.3.resnets."): v
            for k, v in mapped.items()
        }
    if component == "audio_vae":
        return convert_ltx2_audio_vae_to_diffusers(raw)
    if component == "vocoder":
        return {
            key.removeprefix("vocoder.")
            .replace(".conv_pre.", ".conv_in.")
            .replace(".conv_post.", ".conv_out.")
            .replace(".resblocks.", ".resnets.")
            .replace(".ups.", ".upsamplers.")
            .replace(".act_post.", ".act_out.")
            .replace(".downsample.lowpass.filter", ".downsample.filter"): key
            for key in raw
        }
    if component == "connectors":
        return {
            key.removeprefix("model.diffusion_model.")
            .replace("video_embeddings_connector.", "video_connector.")
            .replace("audio_embeddings_connector.", "audio_connector.")
            .replace("transformer_1d_blocks.", "transformer_blocks.")
            .replace(".q_norm.", ".norm_q.")
            .replace(".k_norm.", ".norm_k.")
            .replace("text_embedding_projection.video_aggregate_embed.", "video_text_proj_in.")
            .replace("text_embedding_projection.audio_aggregate_embed.", "audio_text_proj_in."): key
            for key in keys
            if "_embeddings_connector." in key or key.startswith("text_embedding_projection.")
        }
    raise ValueError("joy_echo unknown component")


def load_component(directory, component, cls, *, device="cpu"):
    directory = Path(directory)
    config = json.loads((directory / component / "config.json").read_text())
    with init_empty_weights():
        module = cls.from_config(config)
    expected = module.state_dict()
    with safe_open(
        directory / "echo15_full_dmd/model.safetensors", framework="pt", device=device
    ) as source:
        mapping = component_mapping(component, source.keys())
        if set(expected) != set(mapping):
            raise ValueError(
                "joy_echo component keys disagree with the complete release: " + component
            )
        for target, name in mapping.items():
            raw = source.get_tensor(name)
            if raw.shape != expected[target].shape or not torch.is_floating_point(raw):
                raise ValueError("joy_echo incompatible component weight: " + name)
            if not torch.isfinite(raw).all():
                raise ValueError("joy_echo nonfinite weight: " + name)
            set_module_tensor_to_device(module, target, device, value=raw.float())
    return module.to(device).eval()


def load_text(directory):
    from transformers import Gemma3TextConfig, Gemma3TextModel

    directory = Path(directory) / "gemma"
    config = Gemma3TextConfig.from_dict(
        json.loads((directory / "config.json").read_text())["text_config"]
    )
    if (
        config.hidden_size,
        config.num_hidden_layers,
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
        config.sliding_window,
    ) != (3840, 48, 16, 8, 256, 1024):
        raise NotImplementedError(
            "joy_echo requires the complete published Gemma 3 12B text backbone"
        )
    with init_empty_weights():
        module = Gemma3TextModel(config)
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    from contextlib import ExitStack

    with ExitStack() as stack:
        files = {}
        for target, expected in module.state_dict().items():
            name = "language_model.model." + target
            shard = index.get(name)
            if not shard or Path(shard).name != shard:
                raise ValueError("joy_echo missing or unsafe Gemma shard")
            if shard not in files:
                files[shard] = stack.enter_context(
                    safe_open(directory / shard, framework="pt", device="cpu")
                )
            raw = files[shard].get_tensor(name)
            if (
                raw.dtype != torch.bfloat16
                or raw.shape != expected.shape
                or not torch.isfinite(raw).all()
            ):
                raise ValueError("joy_echo invalid Gemma weight: " + name)
            set_module_tensor_to_device(module, target, "cpu", value=raw.float())
    module.set_attn_implementation("eager")
    return module.eval()
