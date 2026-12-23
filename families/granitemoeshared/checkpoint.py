# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GraniteMoEShared safetensors layout and validation."""

from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open

from .config import GraniteMoeSharedConfig, read_object


BF16 = np.dtype(ml_dtypes.bfloat16)
STORAGE = {"bf16": BF16, "fp32": np.dtype(np.float32)}


def _layout(cfg: GraniteMoeSharedConfig):
    hidden = cfg.hidden_size
    inner = cfg.intermediate_size
    experts = cfg.num_local_experts
    shared = cfg.shared_intermediate_size
    yield "embed", "model.embed_tokens.weight", (cfg.vocab_size, hidden)
    yield "final_norm", "model.norm.weight", (hidden,)
    if not cfg.tie_word_embeddings:
        yield "lm_head", "lm_head.weight", (cfg.vocab_size, hidden)
    for index in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{index}"
        names = (
            ("input_norm", "input_layernorm", (hidden,)),
            ("post_attn_norm", "post_attention_layernorm", (hidden,)),
            ("q_proj", "self_attn.q_proj", (hidden, hidden)),
            ("k_proj", "self_attn.k_proj", (cfg.kv_width, hidden)),
            ("v_proj", "self_attn.v_proj", (cfg.kv_width, hidden)),
            ("o_proj", "self_attn.o_proj", (hidden, hidden)),
            ("router", "block_sparse_moe.router.layer", (experts, hidden)),
            ("expert_in", "block_sparse_moe.input_linear", (experts, 2 * inner, hidden)),
            ("expert_out", "block_sparse_moe.output_linear", (experts, hidden, inner)),
            ("shared_in", "shared_mlp.input_linear", (2 * shared, hidden)),
            ("shared_out", "shared_mlp.output_linear", (hidden, shared)),
        )
        for key, name, shape in names:
            yield f"layer.{index}.{key}", f"{prefix}.{name}.weight", shape


def expected_tensors(config: GraniteMoeSharedConfig) -> dict[str, tuple[int, ...]]:
    return {name: shape for _, name, shape in _layout(config)}


def _open_safetensors(model_dir: Path) -> dict:
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        reader = safe_open(model_dir / "model.safetensors", framework="numpy")
        return dict.fromkeys(reader.keys(), reader)
    index = read_object(index_path).get("weight_map")
    if not isinstance(index, dict) or not index:
        raise ValueError("model.safetensors.index.json has no weight_map")
    readers = {}
    for shard in index.values():
        if (
            not isinstance(shard, str)
            or "/" in shard
            or chr(92) in shard
            or Path(shard).name != shard
            or not shard.endswith(".safetensors")
        ):
            raise ValueError(f"invalid shard filename: {shard!r}")
        if shard not in readers:
            readers[shard] = safe_open(model_dir / shard, framework="numpy")
    for shard, reader in readers.items():
        if set(reader.keys()) != {name for name, file in index.items() if file == shard}:
            raise ValueError(f"{shard} tensors do not match the shard index")
    return {name: readers[shard] for name, shard in index.items()}


class GraniteMoeSharedWeights:
    """Network weights kept in the selected storage precision."""

    def __init__(
        self, model_dir: Path, config: GraniteMoeSharedConfig, storage: np.dtype = STORAGE["fp32"]
    ):
        self.storage = np.dtype(storage)
        if self.storage not in STORAGE.values():
            raise ValueError(f"unsupported GraniteMoEShared weight dtype {storage}")
        readers = _open_safetensors(model_dir)
        expected = expected_tensors(config)
        if readers.keys() != expected.keys():
            missing = sorted(expected.keys() - readers.keys())
            unexpected = sorted(readers.keys() - expected.keys())
            raise ValueError(
                f"GraniteMoEShared tensors differ: missing={missing}, unexpected={unexpected}"
            )
        for name, shape in expected.items():
            header = readers[name].get_slice(name)
            if tuple(header.get_shape()) != shape:
                raise ValueError(f"{name} shape must be {shape}, got {header.get_shape()}")
            if header.get_dtype() not in ("BF16", "F32"):
                raise ValueError(f"{name} has unsupported dtype {header.get_dtype()}")
        self.tensors = {}
        for key, name, _ in _layout(config):
            tensor = readers[name].get_tensor(name)
            if not np.isfinite(tensor).all():
                raise ValueError(f"{name} contains nonfinite weights")
            self.tensors[key] = np.ascontiguousarray(tensor, dtype=self.storage)
        if config.tie_word_embeddings:
            self.tensors["lm_head"] = self.tensors["embed"]

    def nbytes(self) -> int:
        return sum(tensor.nbytes for tensor in {id(t): t for t in self.tensors.values()}.values())

    def release(self) -> None:
        self.tensors.clear()


def quantized_tensors(model_dir: Path) -> list[str]:
    """Tensor names that only a quantized checkpoint has."""
    suffixes = ("weight_scale", "input_scale", "weight_scale_2", "_amax")
    return sorted(name for name in _open_safetensors(model_dir) if name.endswith(suffixes))
