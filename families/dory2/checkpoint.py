# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and read the BF16 safetensors weights of a Dory2.0 checkpoint."""

from __future__ import annotations

from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open

from .config import FULL_ATTENTION, LINEAR_ATTENTION, Dory2Config, read_json


BF16 = np.dtype(ml_dtypes.bfloat16)


def expected_tensors(cfg: Dory2Config) -> dict[str, tuple[int, ...]]:
    h = cfg.hidden_size
    inner = cfg.intermediate_size
    cond = cfg.loop_conditioning_hidden_size
    rank = cfg.loop_adapter_rank
    m = cfg.linear_num_householder

    tensors: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (cfg.vocab_size, h),
        "model.norm_f.weight": (h,),
        "lm_head.weight": (cfg.vocab_size, h),
        "model.loop_conditioner.mlp.0.weight": (cond, 2 * cond),
        "model.loop_conditioner.mlp.0.bias": (cond,),
        "model.loop_conditioner.mlp.2.weight": (cond, cond),
        "model.loop_conditioner.mlp.2.bias": (cond,),
        "model.loop_seam.entry_norm.weight": (h,),
        "model.loop_seam.entry_gamma.weight": (h, cond),
        "model.loop_seam.entry_gamma.bias": (h,),
        "model.loop_seam.entry_beta.weight": (h, cond),
        "model.loop_seam.entry_beta.bias": (h,),
        "model.loop_seam.exit_gate.weight": (h, cond),
        "model.loop_seam.exit_gate.bias": (h,),
        "model.state_update.proj.weight": (h, h),
        "model.state_update.proj.bias": (h,),
        "model.state_update.base_alpha_raw": (h,),
    }
    if cfg.loop_input_mixing:
        tensors["model.loop_seam.input_mix.weight"] = (h, cond)
        tensors["model.loop_seam.input_mix.bias"] = (h,)

    for layer, kind in enumerate(cfg.layer_types):
        prefix = f"model.layers.{layer}."
        shapes: dict[str, tuple[int, ...]] = {"norm.weight": (h,)}
        if kind == LINEAR_ATTENTION:
            shapes.update(
                {
                    "mixer.z_proj.weight": (cfg.value_width, h),
                    "mixer.v_proj.weight": (m * cfg.value_width, h),
                    "mixer.k_proj.weight": (m * cfg.key_width, h),
                    "mixer.q_proj.weight": (cfg.key_width, h),
                    "mixer.b_proj.weight": (m * cfg.linear_num_value_heads, h),
                    "mixer.a_proj.weight": (cfg.linear_num_value_heads, h),
                    "mixer.conv1d.weight": (cfg.conv_width, 1, cfg.linear_conv_kernel_dim),
                    "mixer.A_log": (cfg.linear_num_value_heads,),
                    "mixer.dt_bias": (cfg.linear_num_value_heads,),
                    "mixer.norm.weight": (cfg.value_width,),
                    "mixer.out_proj.weight": (h, cfg.value_width),
                }
            )
        elif kind == FULL_ATTENTION:
            shapes.update(
                {
                    "mixer.q_proj.weight": (cfg.q_width, h),
                    "mixer.k_proj.weight": (cfg.kv_width, h),
                    "mixer.v_proj.weight": (cfg.kv_width, h),
                    "mixer.o_proj.weight": (h, cfg.q_width),
                }
            )
        else:
            shapes.update(
                {
                    "mixer.up_proj.weight": (inner, h),
                    "mixer.down_proj.weight": (h, inner),
                }
            )
        if layer >= cfg.n_input_layers:
            shapes.update(
                {
                    "loop_conditioning.gamma_head.weight": (h, cond),
                    "loop_conditioning.gamma_head.bias": (h,),
                    "loop_conditioning.beta_head.weight": (h, cond),
                    "loop_conditioning.beta_head.bias": (h,),
                    "loop_conditioning.gate_head.weight": (h, cond),
                    "loop_conditioning.gate_head.bias": (h,),
                }
            )
            if rank > 0:
                shapes.update(
                    {
                        "loop_conditioning.adapter_gate.weight": (rank, cond),
                        "loop_conditioning.adapter_gate.bias": (rank,),
                        "loop_conditioning.down_proj.weight": (rank, h),
                        "loop_conditioning.up_proj.weight": (h, rank),
                    }
                )
        tensors.update({prefix + name: shape for name, shape in shapes.items()})
    return tensors


def _resolve_shard_files(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    single_path = model_dir / "model.safetensors"
    if index_path.is_file():
        index = read_json(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Dory2 model.safetensors.index.json has an invalid weight_map")
        shards: list[Path] = []
        seen: set[str] = set()
        for shard_name in weight_map.values():
            if type(shard_name) is not str or not shard_name or Path(shard_name).name != shard_name:
                raise ValueError(f"Dory2 index contains invalid shard filename {shard_name!r}")
            if shard_name not in seen:
                seen.add(shard_name)
                shard_path = model_dir / shard_name
                if not shard_path.is_file():
                    raise ValueError(f"Dory2 safetensors shard is missing: {shard_name}")
                shards.append(shard_path)
        return shards
    if single_path.is_file():
        return [single_path]
    raise ValueError("Dory2 checkpoint must contain model.safetensors or model.safetensors.index.json")


def load_weights(model_dir: Path, cfg: Dory2Config) -> dict[str, np.ndarray]:
    expected = expected_tensors(cfg)
    shard_paths = _resolve_shard_files(model_dir)
    loaded: dict[str, np.ndarray] = {}
    for shard_path in shard_paths:
        with safe_open(shard_path, framework="numpy") as reader:
            for name in reader.keys():
                if name in loaded:
                    raise ValueError(f"Dory2 checkpoint duplicates tensor {name!r} across shards")
                if name not in expected:
                    raise ValueError(f"Dory2 checkpoint contains unexpected tensor {name!r}")
                shape = expected[name]
                tensor = reader.get_slice(name)
                if tensor.get_dtype() != "BF16" or tuple(tensor.get_shape()) != shape:
                    raise ValueError(
                        f"Dory2 expected BF16 {name} with shape {shape}, "
                        f"got {tensor.get_dtype()} {tuple(tensor.get_shape())}"
                    )
                loaded[name] = reader.get_tensor(name)
    missing = expected.keys() - loaded.keys()
    if missing:
        raise ValueError(f"Dory2 checkpoint is missing tensors: {sorted(missing)}")
    return loaded
