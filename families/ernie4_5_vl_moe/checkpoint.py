# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read and pack the BF16 expert banks in the original checkpoint layout."""

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


def expected_tensors(config) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Return the tensor names, storage types and shapes of the original layout."""
    tensors = {}

    def add(name, shape, dtype="BF16"):
        tensors[name] = (dtype, shape)

    def projection(name, out_width, in_width, *, bias=False):
        add(name + ".weight", (out_width, in_width))
        if bias:
            add(name + ".bias", (out_width,))

    def norm(name, width, *, bias=False):
        add(name + ".weight", (width,))
        if bias:
            add(name + ".bias", (width,))

    def mlp(name, width, middle):
        projection(name + ".gate_proj", middle, width)
        projection(name + ".up_proj", middle, width)
        projection(name + ".down_proj", width, middle)

    text, vision = config.text, config.vision
    width = text.width
    kv_width = text.kv_heads * text.head_dim
    add("model.embed_tokens.weight", (text.vocab_size, width))
    projection("lm_head", text.vocab_size, width)
    norm("model.norm", width)
    for layer in range(text.layers):
        prefix = f"model.layers.{layer}"
        norm(prefix + ".input_layernorm", width)
        norm(prefix + ".post_attention_layernorm", width)
        for name, out_width in (
            ("q_proj", width),
            ("k_proj", kv_width),
            ("v_proj", kv_width),
            ("o_proj", width),
        ):
            projection(f"{prefix}.self_attn.{name}", out_width, width)
        feed_forward = prefix + ".mlp"
        if layer == 0:
            mlp(feed_forward, width, text.dense_width)
            continue
        add(feed_forward + ".gate.weight", (width, text.experts_per_bank), "F32")
        add(feed_forward + ".gate.weight_1", (width, text.experts_per_bank), "F32")
        add(
            feed_forward + ".moe_statics.e_score_correction_bias", (2, text.experts_per_bank), "F32"
        )
        for bank, middle in enumerate(text.expert_widths):
            for expert in range(text.experts_per_bank):
                expert_id = bank * text.experts_per_bank + expert
                mlp(f"{feed_forward}.experts.{expert_id}", width, middle)
        mlp(feed_forward + ".shared_experts", width, text.shared_experts * text.expert_widths[0])

    width = vision.width
    projection("vision_model.patch_embed.proj", width, vision.patch_values)
    norm("vision_model.ln", width, bias=True)
    for block in range(vision.depth):
        prefix = f"vision_model.blocks.{block}"
        norm(prefix + ".norm1", width, bias=True)
        norm(prefix + ".norm2", width, bias=True)
        projection(prefix + ".attn.qkv", 3 * width, width, bias=True)
        projection(prefix + ".attn.proj", width, width, bias=True)
        projection(prefix + ".mlp.fc1", 4 * width, width, bias=True)
        projection(prefix + ".mlp.fc2", width, 4 * width, bias=True)

    resampler = "model.resampler_model"
    spatial_width = 4 * width
    for name, input_width in (
        ("spatial_linear", spatial_width),
        ("temporal_linear", 2 * spatial_width),
    ):
        prefix = f"{resampler}.{name}"
        projection(prefix + ".0", spatial_width, input_width, bias=True)
        projection(prefix + ".2", spatial_width, spatial_width, bias=True)
        norm(prefix + ".3", spatial_width, bias=True)
    projection(resampler + ".mlp", text.width, spatial_width, bias=True)
    norm(resampler + ".after_norm", text.width)
    return tensors


class CheckpointWeights:
    """Open the indexed shards as read-only files and verify metadata before loading tensors."""

    def __init__(self, directory: Path, tensors: dict[str, tuple[str, tuple[int, ...]]]):
        self.directory = directory
        self.tensors = tensors
        self._stack = ExitStack()
        self._files = {}
        self._index = {}

    def __enter__(self):
        import ml_dtypes
        from safetensors import safe_open

        index = json.loads((self.directory / "model.safetensors.index.json").read_text()).get(
            "weight_map"
        )
        if not isinstance(index, dict) or index.keys() != self.tensors.keys():
            raise ValueError("ERNIE VL checkpoint index does not match the expected tensor names")
        by_file: dict[str, set[str]] = {}
        for key, name in index.items():
            if (
                not isinstance(name, str)
                or "/" in name
                or "\\" in name
                or not name.endswith(".safetensors")
            ):
                raise ValueError(f"Invalid ERNIE VL shard for {key}")
            by_file.setdefault(name, set()).add(key)

        with ExitStack() as stack:
            files = {}
            for name, keys in by_file.items():
                shard = stack.enter_context(safe_open(self.directory / name, framework="np"))
                if set(shard.keys()) != keys:
                    raise ValueError(f"ERNIE VL shard {name} differs from its index")
                for key in keys:
                    dtype, shape = self.tensors[key]
                    tensor = shard.get_slice(key)
                    if tensor.get_dtype() != dtype or tuple(tensor.get_shape()) != shape:
                        raise ValueError(f"{key} requires {dtype} with shape {shape}")
                files[name] = shard
            self._files = files
            self._index = index
            self._stack = stack.pop_all()
        self._bf16 = np.dtype(ml_dtypes.bfloat16)
        return self

    def __exit__(self, *exc):
        self._files.clear()
        self._index.clear()
        return self._stack.__exit__(*exc)

    def __getitem__(self, key):
        return self._files[self._index[key]].get_tensor(key)

    def expert_bank(self, prefix, first, size, width, middle):
        def read(key):
            tensor = self[key]
            if tensor.dtype != self._bf16:
                raise ValueError(f"{key} must be BF16")
            return tensor.view(np.uint16)

        packed = pack_expert_bank(read, prefix, first, size, width, middle)
        return ExpertBank(packed.gate_up.view(self._bf16), packed.down.view(self._bf16))


@dataclass(frozen=True)
class ExpertBank:
    gate_up: np.ndarray
    down: np.ndarray


def pack_expert_bank(
    read: Callable[[str], np.ndarray],
    prefix: str,
    first: int,
    size: int,
    width: int,
    middle: int,
) -> ExpertBank:
    """Pack one modality, retaining the original BF16 bit patterns for TensorRT."""
    gate_up = np.empty((size, 2 * middle, width), dtype=np.uint16)
    down = np.empty((size, width, middle), dtype=np.uint16)
    for local in range(size):
        key = f"{prefix}.{first + local}"
        for projection, target in (
            ("gate_proj", gate_up[local, :middle]),
            ("up_proj", gate_up[local, middle:]),
            ("down_proj", down[local]),
        ):
            name = f"{key}.{projection}.weight"
            tensor = read(name)
            if tensor.dtype != np.uint16 or tensor.shape != target.shape:
                raise ValueError(f"{name} must be BF16 with shape {target.shape}")
            np.copyto(target, tensor, casting="no")
    return ExpertBank(gate_up, down)
