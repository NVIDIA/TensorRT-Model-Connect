# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate Video-LLaVA checkpoint headers and map native BF16 weights."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

import ml_dtypes
import numpy as np

from .config import ModelConfig, read_json

BF16 = np.dtype(ml_dtypes.bfloat16)
IMAGE_TOWER = "image_tower.vision_model"
VIDEO_TOWER = "video_tower.vision_model"
PROJECTOR = "multi_modal_projector"
TEXT = "language_model.model"
LM_HEAD = "language_model.lm_head"


def expected_shapes(config: ModelConfig) -> dict[str, tuple[int, ...]]:
    vision, text = config.vision, config.text
    vh, th = vision.hidden_size, text.hidden_size
    kv = text.kv_width
    result: dict[str, tuple[int, ...]] = {
        f"{PROJECTOR}.linear_1.weight": (th, vh),
        f"{PROJECTOR}.linear_1.bias": (th,),
        f"{PROJECTOR}.linear_2.weight": (th, th),
        f"{PROJECTOR}.linear_2.bias": (th,),
        f"{TEXT}.embed_tokens.weight": (text.vocab_size, th),
        f"{TEXT}.norm.weight": (th,),
        f"{LM_HEAD}.weight": (text.vocab_size, th),
    }
    for tower in (IMAGE_TOWER, VIDEO_TOWER):
        result[f"{tower}.embeddings.class_embedding"] = (vh,)
        result[f"{tower}.embeddings.patch_embedding.weight"] = (
            vh,
            3,
            vision.patch_size,
            vision.patch_size,
        )
        result[f"{tower}.embeddings.position_embedding.weight"] = (vision.num_positions, vh)
        result[f"{tower}.pre_layrnorm.weight"] = (vh,)
        result[f"{tower}.pre_layrnorm.bias"] = (vh,)
        result[f"{tower}.post_layernorm.weight"] = (vh,)
        result[f"{tower}.post_layernorm.bias"] = (vh,)
        for layer in range(vision.num_hidden_layers):
            prefix = f"{tower}.encoder.layers.{layer}"
            for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
                result[f"{prefix}.self_attn.{proj}.weight"] = (vh, vh)
                result[f"{prefix}.self_attn.{proj}.bias"] = (vh,)
            for norm in ("layer_norm1", "layer_norm2"):
                result[f"{prefix}.{norm}.weight"] = (vh,)
                result[f"{prefix}.{norm}.bias"] = (vh,)
            result[f"{prefix}.mlp.fc1.weight"] = (vision.intermediate_size, vh)
            result[f"{prefix}.mlp.fc1.bias"] = (vision.intermediate_size,)
            result[f"{prefix}.mlp.fc2.weight"] = (vh, vision.intermediate_size)
            result[f"{prefix}.mlp.fc2.bias"] = (vh,)

    for layer in range(text.num_hidden_layers):
        prefix = f"{TEXT}.layers.{layer}"
        result[f"{prefix}.self_attn.q_proj.weight"] = (th, th)
        result[f"{prefix}.self_attn.k_proj.weight"] = (kv, th)
        result[f"{prefix}.self_attn.v_proj.weight"] = (kv, th)
        result[f"{prefix}.self_attn.o_proj.weight"] = (th, th)
        result[f"{prefix}.input_layernorm.weight"] = (th,)
        result[f"{prefix}.post_attention_layernorm.weight"] = (th,)
        result[f"{prefix}.mlp.gate_proj.weight"] = (text.intermediate_size, th)
        result[f"{prefix}.mlp.up_proj.weight"] = (text.intermediate_size, th)
        result[f"{prefix}.mlp.down_proj.weight"] = (th, text.intermediate_size)
    return result


class CheckpointWeights:
    """Validate all safetensors headers before exposing on-demand BF16 tensors."""

    def __init__(self, root: Path, shapes: dict[str, tuple[int, ...]]) -> None:
        self.root = Path(root)
        self.shapes = shapes
        self._index: dict[str, str] = {}
        self._readers: dict[str, object] = {}
        self._stack = ExitStack()

    def __enter__(self) -> CheckpointWeights:
        from safetensors import safe_open

        index_path = self.root / "model.safetensors.index.json"
        if index_path.is_file():
            weight_map = read_json(index_path).get("weight_map")
            if not isinstance(weight_map, dict) or set(weight_map) != set(self.shapes):
                raise ValueError("Video-LLaVA weight_map does not match the expected tensor schema")
            for shard in weight_map.values():
                if (
                    not isinstance(shard, str)
                    or Path(shard).name != shard
                    or not shard.endswith(".safetensors")
                ):
                    raise ValueError(f"Invalid Video-LLaVA shard filename {shard!r}")
            index = dict(weight_map)
        else:
            index = dict.fromkeys(self.shapes, "model.safetensors")

        with ExitStack() as stack:
            readers = {
                shard: stack.enter_context(safe_open(self.root / shard, framework="numpy"))
                for shard in sorted(set(index.values()))
            }
            for shard, reader in readers.items():
                expected_in_shard = {k for k, v in index.items() if v == shard}
                actual_in_shard = set(reader.keys())
                if actual_in_shard != expected_in_shard:
                    missing = sorted(expected_in_shard - actual_in_shard)[:8]
                    unexpected = sorted(actual_in_shard - expected_in_shard)[:8]
                    raise ValueError(
                        f"Video-LLaVA shard {shard!r} differs: missing {missing}, unexpected {unexpected}"
                    )
            for key, shape in self.shapes.items():
                header = readers[index[key]].get_slice(key)
                if header.get_dtype() != "BF16" or tuple(header.get_shape()) != shape:
                    raise ValueError(f"{key} requires BF16 with shape {shape}")
            self._index = index
            self._readers = readers
            self._stack = stack.pop_all()
        return self

    def __getitem__(self, key: str) -> np.ndarray:
        if not self._readers:
            raise RuntimeError("Video-LLaVA checkpoint weight reader is closed")
        tensor = self._readers[self._index[key]].get_tensor(key)
        arr = np.ascontiguousarray(tensor, dtype=BF16)
        # BF16 NaN and Inf have all 8 exponent bits set (0x7F80).
        if np.any((arr.view(np.uint16) & 0x7F80) == 0x7F80):
            raise ValueError(f"Video-LLaVA tensor {key!r} contains non-finite values")
        return arr

    def __exit__(self, *exc) -> None:
        self._readers = {}
        self._index = {}
        return self._stack.__exit__(*exc)
