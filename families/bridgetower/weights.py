# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint weight loading and strict shape/dtype validation for BridgeTower."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import BridgeTowerConfig

_FLOATING_SAFETENSORS_DTYPES = frozenset({"F32", "F16", "BF16"})


@dataclass(frozen=True)
class LoadedWeights:
    tensors: dict[str, np.ndarray]
    has_itc_heads: bool
    has_itm_head: bool


def expected_backbone_shapes(cfg: BridgeTowerConfig) -> dict[str, tuple[int, ...]]:
    v = cfg.vision
    t = cfg.text
    d = cfg.hidden_size
    shapes: dict[str, tuple[int, ...]] = {
        "token_type_embeddings.weight": (2, d),
        "vision_model.visual.embeddings.class_embedding": (v.hidden_size,),
        "vision_model.visual.embeddings.position_embedding.weight": (v.num_positions, v.hidden_size),
        "vision_model.visual.embeddings.patch_embedding.weight": (
            v.hidden_size,
            v.num_channels,
            v.patch_size,
            v.patch_size,
        ),
        "vision_model.visual.ln_pre.weight": (v.hidden_size,),
        "vision_model.visual.ln_pre.bias": (v.hidden_size,),
        "vision_model.visual.ln_post.weight": (v.hidden_size,),
        "vision_model.visual.ln_post.bias": (v.hidden_size,),
        "text_model.embeddings.word_embeddings.weight": (t.vocab_size, t.hidden_size),
        "text_model.embeddings.position_embeddings.weight": (
            t.max_position_embeddings,
            t.hidden_size,
        ),
        "text_model.embeddings.token_type_embeddings.weight": (t.type_vocab_size, t.hidden_size),
        "text_model.embeddings.LayerNorm.weight": (t.hidden_size,),
        "text_model.embeddings.LayerNorm.bias": (t.hidden_size,),
        "cross_modal_text_layernorm.weight": (d,),
        "cross_modal_text_layernorm.bias": (d,),
        "cross_modal_image_layernorm.weight": (d,),
        "cross_modal_image_layernorm.bias": (d,),
        "cross_modal_text_pooler.dense.weight": (d, d),
        "cross_modal_text_pooler.dense.bias": (d,),
        "cross_modal_image_pooler.dense.weight": (d, d),
        "cross_modal_image_pooler.dense.bias": (d,),
    }

    if cfg.share_cross_modal_transformer_layers:
        shapes["cross_modal_text_transform.weight"] = (d, t.hidden_size)
        shapes["cross_modal_text_transform.bias"] = (d,)
        shapes["cross_modal_image_transform.weight"] = (d, v.hidden_size)
        shapes["cross_modal_image_transform.bias"] = (d,)
    else:
        for idx in range(cfg.num_hidden_layers):
            shapes[f"cross_modal_text_transform.{idx}.weight"] = (d, t.hidden_size)
            shapes[f"cross_modal_text_transform.{idx}.bias"] = (d,)
            shapes[f"cross_modal_image_transform.{idx}.weight"] = (d, v.hidden_size)
            shapes[f"cross_modal_image_transform.{idx}.bias"] = (d,)

    for idx in range(v.effective_layers):
        p = f"vision_model.visual.transformer.resblocks.{idx}"
        shapes[f"{p}.ln_1.weight"] = (v.hidden_size,)
        shapes[f"{p}.ln_1.bias"] = (v.hidden_size,)
        shapes[f"{p}.attn.in_proj_weight"] = (3 * v.hidden_size, v.hidden_size)
        shapes[f"{p}.attn.in_proj_bias"] = (3 * v.hidden_size,)
        shapes[f"{p}.attn.out_proj.weight"] = (v.hidden_size, v.hidden_size)
        shapes[f"{p}.attn.out_proj.bias"] = (v.hidden_size,)
        shapes[f"{p}.ln_2.weight"] = (v.hidden_size,)
        shapes[f"{p}.ln_2.bias"] = (v.hidden_size,)
        shapes[f"{p}.mlp.c_fc.weight"] = (4 * v.hidden_size, v.hidden_size)
        shapes[f"{p}.mlp.c_fc.bias"] = (4 * v.hidden_size,)
        shapes[f"{p}.mlp.c_proj.weight"] = (v.hidden_size, 4 * v.hidden_size)
        shapes[f"{p}.mlp.c_proj.bias"] = (v.hidden_size,)

    for idx in range(t.num_hidden_layers):
        p = f"text_model.encoder.layer.{idx}"
        for proj in ("query", "key", "value"):
            shapes[f"{p}.attention.self.{proj}.weight"] = (t.hidden_size, t.hidden_size)
            shapes[f"{p}.attention.self.{proj}.bias"] = (t.hidden_size,)
        shapes[f"{p}.attention.output.dense.weight"] = (t.hidden_size, t.hidden_size)
        shapes[f"{p}.attention.output.dense.bias"] = (t.hidden_size,)
        shapes[f"{p}.attention.output.LayerNorm.weight"] = (t.hidden_size,)
        shapes[f"{p}.attention.output.LayerNorm.bias"] = (t.hidden_size,)
        shapes[f"{p}.intermediate.dense.weight"] = (t.intermediate_size, t.hidden_size)
        shapes[f"{p}.intermediate.dense.bias"] = (t.intermediate_size,)
        shapes[f"{p}.output.dense.weight"] = (t.hidden_size, t.intermediate_size)
        shapes[f"{p}.output.dense.bias"] = (t.hidden_size,)
        shapes[f"{p}.output.LayerNorm.weight"] = (t.hidden_size,)
        shapes[f"{p}.output.LayerNorm.bias"] = (t.hidden_size,)

    for branch in ("cross_modal_text_layers", "cross_modal_image_layers"):
        for idx in range(cfg.num_hidden_layers):
            p = f"{branch}.{idx}"
            for attn_name in ("attention", "crossattention"):
                for proj in ("query", "key", "value"):
                    shapes[f"{p}.{attn_name}.self.{proj}.weight"] = (d, d)
                    shapes[f"{p}.{attn_name}.self.{proj}.bias"] = (d,)
                shapes[f"{p}.{attn_name}.output.dense.weight"] = (d, d)
                shapes[f"{p}.{attn_name}.output.dense.bias"] = (d,)
                shapes[f"{p}.{attn_name}.output.LayerNorm.weight"] = (d,)
                shapes[f"{p}.{attn_name}.output.LayerNorm.bias"] = (d,)
            shapes[f"{p}.intermediate.dense.weight"] = (t.intermediate_size, d)
            shapes[f"{p}.intermediate.dense.bias"] = (t.intermediate_size,)
            shapes[f"{p}.output.dense.weight"] = (d, t.intermediate_size)
            shapes[f"{p}.output.dense.bias"] = (d,)
            shapes[f"{p}.output.LayerNorm.weight"] = (d,)
            shapes[f"{p}.output.LayerNorm.bias"] = (d,)

    if cfg.num_hidden_layers > 1:
        for branch in ("cross_modal_text_link_tower", "cross_modal_image_link_tower"):
            prefixes = [branch] if cfg.share_link_tower_layers else [
                f"{branch}.{idx}" for idx in range(cfg.num_hidden_layers - 1)
            ]
            for p in prefixes:
                shapes[f"{p}.LayerNorm.weight"] = (d,)
                shapes[f"{p}.LayerNorm.bias"] = (d,)
                if cfg.link_tower_type == "scaled_add":
                    shapes[f"{p}.scaled_factor"] = ()
                elif cfg.link_tower_type == "interpolate":
                    shapes[f"{p}.beta"] = ()

    return shapes


def expected_itc_head_shapes(cfg: BridgeTowerConfig) -> dict[str, tuple[int, ...]]:
    d = cfg.hidden_size
    c = cfg.contrastive_hidden_size
    return {
        "itc_text_head.fc.weight": (c, cfg.text.hidden_size),
        "itc_text_head.fc.bias": (c,),
        "itc_image_head.fc.weight": (c, d),
        "itc_image_head.fc.bias": (c,),
        "itc_cross_modal_head.fc.weight": (c, 2 * d),
        "itc_cross_modal_head.fc.bias": (c,),
    }


def expected_itm_head_shapes(cfg: BridgeTowerConfig) -> dict[str, tuple[int, ...]]:
    return {
        "itm_score.fc.weight": (2, 2 * cfg.hidden_size),
        "itm_score.fc.bias": (2,),
    }


_LEGACY_VISION_ALIASES = {
    "vision_model.visual.embeddings.class_embedding": "vision_model.visual.class_embedding",
    "vision_model.visual.embeddings.position_embedding.weight": (
        "vision_model.visual.positional_embedding"
    ),
    "vision_model.visual.embeddings.patch_embedding.weight": "vision_model.visual.conv1.weight",
}


def _resolve_raw_key(raw_keys: set[str], canonical: str, prefix: str) -> str | None:
    direct = f"{prefix}{canonical}"
    if direct in raw_keys:
        return direct
    alias = _LEGACY_VISION_ALIASES.get(canonical)
    if alias is not None:
        legacy = f"{prefix}{alias}"
        if legacy in raw_keys:
            return legacy
    return None


def _detect_backbone_prefix(raw_keys: set[str]) -> str:
    if "bridgetower.token_type_embeddings.weight" in raw_keys:
        return "bridgetower."
    if "token_type_embeddings.weight" in raw_keys:
        return ""
    raise ValueError(
        "bridgetower checkpoint is missing token_type_embeddings.weight (with or without "
        "'bridgetower.' prefix)"
    )


def _validate_header_and_select(
    header: dict[str, tuple[tuple[int, ...], str]], cfg: BridgeTowerConfig
) -> tuple[dict[str, str], bool, bool]:
    raw_keys = set(header)
    prefix = _detect_backbone_prefix(raw_keys)

    backbone_expected = expected_backbone_shapes(cfg)
    itc_expected = expected_itc_head_shapes(cfg)
    itm_expected = expected_itm_head_shapes(cfg)

    itc_present = [k for k in itc_expected if k in raw_keys]
    if itc_present and len(itc_present) != len(itc_expected):
        missing = sorted(set(itc_expected) - set(itc_present))
        raise ValueError(f"bridgetower checkpoint has partial ITC head weights; missing: {missing}")
    has_itc = len(itc_present) == len(itc_expected)

    itm_present = [k for k in itm_expected if k in raw_keys]
    if itm_present and len(itm_present) != len(itm_expected):
        missing = sorted(set(itm_expected) - set(itm_present))
        raise ValueError(f"bridgetower checkpoint has partial ITM head weights; missing: {missing}")
    has_itm = len(itm_present) == len(itm_expected)

    selected: dict[str, str] = {}
    for canonical, expected_shape in backbone_expected.items():
        raw_key = _resolve_raw_key(raw_keys, canonical, prefix)
        if raw_key is None:
            raise ValueError(f"bridgetower checkpoint is missing required tensor {canonical!r}")
        shape, dtype = header[raw_key]
        if shape != expected_shape:
            raise ValueError(
                f"bridgetower tensor {raw_key!r} has shape {shape}, expected {expected_shape}"
            )
        if dtype not in _FLOATING_SAFETENSORS_DTYPES:
            raise ValueError(
                f"bridgetower tensor {raw_key!r} has unsupported dtype {dtype!r}; expected F32/F16/BF16"
            )
        selected[canonical] = raw_key

    for head_present, head_expected in ((has_itc, itc_expected), (has_itm, itm_expected)):
        if not head_present:
            continue
        for canonical, expected_shape in head_expected.items():
            shape, dtype = header[canonical]
            if shape != expected_shape:
                raise ValueError(
                    f"bridgetower tensor {canonical!r} has shape {shape}, expected {expected_shape}"
                )
            if dtype not in _FLOATING_SAFETENSORS_DTYPES:
                raise ValueError(
                    f"bridgetower tensor {canonical!r} has unsupported dtype {dtype!r}"
                )
            selected[canonical] = canonical

    return selected, has_itc, has_itm


def _torch_dtype_tag(dtype: Any) -> str:
    name = str(dtype)
    if name == "torch.float32":
        return "F32"
    if name == "torch.float16":
        return "F16"
    if name == "torch.bfloat16":
        return "BF16"
    return name


def load_weights(model_dir: Path, cfg: BridgeTowerConfig) -> LoadedWeights:
    st_path = model_dir / "model.safetensors"
    bin_path = model_dir / "pytorch_model.bin"

    if st_path.is_file():
        from safetensors import safe_open

        with safe_open(str(st_path), framework="pt", device="cpu") as handle:
            header = {
                key: (
                    tuple(int(dim) for dim in handle.get_slice(key).get_shape()),
                    str(handle.get_slice(key).get_dtype()),
                )
                for key in handle.keys()
            }
            selected, has_itc, has_itm = _validate_header_and_select(header, cfg)
            tensors: dict[str, np.ndarray] = {}
            for canonical, raw_key in selected.items():
                arr = handle.get_tensor(raw_key).float().numpy()
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"bridgetower tensor {raw_key!r} contains NaN or Inf")
                tensors[canonical] = np.ascontiguousarray(arr, dtype=np.float32)
        return LoadedWeights(tensors=tensors, has_itc_heads=has_itc, has_itm_head=has_itm)

    if bin_path.is_file():
        import torch

        raw_sd = torch.load(bin_path, map_location="cpu", weights_only=True)
        if not isinstance(raw_sd, dict):
            raise ValueError(f"bridgetower checkpoint {bin_path} did not contain a state dict")
        header = {
            key: (tuple(int(dim) for dim in value.shape), _torch_dtype_tag(value.dtype))
            for key, value in raw_sd.items()
            if isinstance(value, torch.Tensor)
        }
        selected, has_itc, has_itm = _validate_header_and_select(header, cfg)
        tensors = {}
        for canonical, raw_key in selected.items():
            arr = raw_sd[raw_key].detach().to(dtype=torch.float32).numpy()
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"bridgetower tensor {raw_key!r} contains NaN or Inf")
            tensors[canonical] = np.ascontiguousarray(arr, dtype=np.float32)
        return LoadedWeights(tensors=tensors, has_itc_heads=has_itc, has_itm_head=has_itm)

    raise FileNotFoundError(
        f"bridgetower checkpoint requires model.safetensors or pytorch_model.bin in {model_dir}"
    )
