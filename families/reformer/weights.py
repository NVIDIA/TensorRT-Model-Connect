# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read and validate the Reformer PyTorch checkpoint (``pytorch_model.bin``).

Every tensor name, dtype (``torch.float32``), and shape is checked against the
validated ``ReformerConfig`` before building the TensorRT network, and all
values must be finite. Non-persistent attention mask scalar buffers and the
unused LM-head bias entries present in the published checkpoint are explicitly
allowed and ignored to match ``transformers`` ``ReformerModelWithLMHead``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ReformerConfig


@dataclass(frozen=True)
class LayerWeights:
    kind: str  # "local" or "lsh"
    attn_ln_weight: np.ndarray  # [hidden_size]
    attn_ln_bias: np.ndarray  # [hidden_size]
    query_weight: np.ndarray | None  # [all_head_size, hidden_size] (local)
    key_weight: np.ndarray | None  # [all_head_size, hidden_size] (local)
    query_key_weight: np.ndarray | None  # [all_head_size, hidden_size] (lsh)
    value_weight: np.ndarray  # [all_head_size, hidden_size]
    attn_out_weight: np.ndarray  # [hidden_size, all_head_size]
    ff_ln_weight: np.ndarray  # [hidden_size]
    ff_ln_bias: np.ndarray  # [hidden_size]
    ff_dense_weight: np.ndarray  # [feed_forward_size, hidden_size]
    ff_dense_bias: np.ndarray  # [feed_forward_size]
    ff_out_weight: np.ndarray  # [hidden_size, feed_forward_size]
    ff_out_bias: np.ndarray  # [hidden_size]


@dataclass(frozen=True)
class ReformerWeights:
    word_embeddings: np.ndarray  # [vocab_size, hidden_size]
    axial_pos_0: np.ndarray | None  # [axial_pos_shape[0], axial_pos_embds_dim[0]]
    axial_pos_1: np.ndarray | None  # [axial_pos_shape[1], axial_pos_embds_dim[1]]
    pos_embeddings: np.ndarray | None  # [max_position_embeddings, hidden_size]
    layers: tuple[LayerWeights, ...]
    final_ln_weight: np.ndarray  # [2 * hidden_size]
    final_ln_bias: np.ndarray  # [2 * hidden_size]
    lm_head_weight: np.ndarray  # [vocab_size, 2 * hidden_size]


def expected_shapes(config: ReformerConfig) -> dict[str, tuple[int, ...]]:
    """Every tensor consumed by the native graph with its required shape."""
    hidden = config.hidden_size
    all_heads = config.all_head_size
    ff = config.feed_forward_size
    shapes: dict[str, tuple[int, ...]] = {
        "reformer.embeddings.word_embeddings.weight": (config.vocab_size, hidden),
        "reformer.encoder.layer_norm.weight": (2 * hidden,),
        "reformer.encoder.layer_norm.bias": (2 * hidden,),
        "lm_head.decoder.weight": (config.vocab_size, 2 * hidden),
    }
    if config.axial_pos_embds:
        shapes["reformer.embeddings.position_embeddings.weights.0"] = (
            config.axial_pos_shape[0],
            1,
            config.axial_pos_embds_dim[0],
        )
        shapes["reformer.embeddings.position_embeddings.weights.1"] = (
            1,
            config.axial_pos_shape[1],
            config.axial_pos_embds_dim[1],
        )
    else:
        shapes["reformer.embeddings.position_embeddings.embedding.weight"] = (
            config.max_position_embeddings,
            hidden,
        )
    for index, kind in enumerate(config.attn_layers):
        prefix = f"reformer.encoder.layers.{index}"
        shapes.update(
            {
                f"{prefix}.attention.layer_norm.weight": (hidden,),
                f"{prefix}.attention.layer_norm.bias": (hidden,),
                f"{prefix}.attention.self_attention.value.weight": (all_heads, hidden),
                f"{prefix}.attention.output.dense.weight": (hidden, all_heads),
                f"{prefix}.feed_forward.layer_norm.weight": (hidden,),
                f"{prefix}.feed_forward.layer_norm.bias": (hidden,),
                f"{prefix}.feed_forward.dense.dense.weight": (ff, hidden),
                f"{prefix}.feed_forward.dense.dense.bias": (ff,),
                f"{prefix}.feed_forward.output.dense.weight": (hidden, ff),
                f"{prefix}.feed_forward.output.dense.bias": (hidden,),
            }
        )
        if kind == "local":
            shapes[f"{prefix}.attention.self_attention.query.weight"] = (all_heads, hidden)
            shapes[f"{prefix}.attention.self_attention.key.weight"] = (all_heads, hidden)
        else:
            shapes[f"{prefix}.attention.self_attention.query_key.weight"] = (all_heads, hidden)
    return shapes


def ignored_checkpoint_keys(config: ReformerConfig) -> set[str]:
    """Known unused buffers and legacy bias entries ignored by ``transformers`` ``ReformerModelWithLMHead``.

    In ``transformers==5.2.0``, ``ReformerOnlyLMHead`` defines ``decoder = nn.Linear(..., bias=False)``
    and does not apply ``lm_head.bias`` or ``lm_head.decoder.bias`` in ``forward_chunk``; both keys
    are ignored to match the pinned reference.
    """
    ignored = {"lm_head.bias", "lm_head.decoder.bias"}
    for index, kind in enumerate(config.attn_layers):
        base = f"reformer.encoder.layers.{index}.attention.self_attention"
        ignored.add(f"{base}.mask_value_float16")
        ignored.add(f"{base}.mask_value_float32")
        if kind == "lsh":
            ignored.add(f"{base}.self_mask_value_float16")
            ignored.add(f"{base}.self_mask_value_float32")
    return ignored


def check_state_metadata(
    metadata: dict[str, tuple[str, tuple[int, ...]]], config: ReformerConfig
) -> None:
    """Validate stored tensor names, dtypes, and shapes before copying weight arrays."""
    expected = expected_shapes(config)
    missing = sorted(set(expected) - set(metadata))
    if missing:
        raise ValueError("Reformer checkpoint is missing tensors: " + ", ".join(missing[:8]))
    unused = sorted(set(metadata) - set(expected) - ignored_checkpoint_keys(config))
    if unused:
        raise ValueError(
            "Reformer checkpoint has tensors this graph does not use: " + ", ".join(unused[:8])
        )
    for name, shape in expected.items():
        dtype_name, stored_shape = metadata[name]
        if dtype_name != "torch.float32":
            raise ValueError(f"Reformer tensor {name} must be torch.float32, got {dtype_name}")
        if stored_shape != shape:
            raise ValueError(f"Reformer tensor {name} must have shape {shape}, got {stored_shape}")


def _open_torch_checkpoint(model_dir: Path) -> dict:
    """Open the family's required ``pytorch_model.bin`` checkpoint."""
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("reformer requires torch in the build environment") from error

    path = Path(model_dir) / "pytorch_model.bin"
    if not path.is_file():
        raise FileNotFoundError(f"reformer requires the PyTorch checkpoint: {path}")
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"reformer checkpoint is not a non-empty tensor state dict: {path}")
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError(f"reformer checkpoint entry {key!r} is not a torch.Tensor")
    return state


def load_weights(model_dir: Path, config: ReformerConfig) -> ReformerWeights:
    """Load and validate every tensor required by the Reformer TensorRT graph."""
    state = _open_torch_checkpoint(model_dir)
    metadata = {name: (str(tensor.dtype), tuple(tensor.shape)) for name, tensor in state.items()}
    check_state_metadata(metadata, config)

    def read_array(name: str) -> np.ndarray:
        array = np.ascontiguousarray(state[name].detach().cpu().numpy(), dtype=np.float32)
        if not np.isfinite(array).all():
            raise ValueError(f"Reformer tensor {name} holds NaN or infinite values")
        return array

    if config.axial_pos_embds:
        axial_pos_0 = np.ascontiguousarray(
            read_array("reformer.embeddings.position_embeddings.weights.0")[:, 0, :]
        )
        axial_pos_1 = np.ascontiguousarray(
            read_array("reformer.embeddings.position_embeddings.weights.1")[0, :, :]
        )
        pos_embeddings = None
    else:
        axial_pos_0 = None
        axial_pos_1 = None
        pos_embeddings = read_array("reformer.embeddings.position_embeddings.embedding.weight")

    layers = []
    for index, kind in enumerate(config.attn_layers):
        prefix = f"reformer.encoder.layers.{index}"
        layers.append(
            LayerWeights(
                kind=kind,
                attn_ln_weight=read_array(f"{prefix}.attention.layer_norm.weight"),
                attn_ln_bias=read_array(f"{prefix}.attention.layer_norm.bias"),
                query_weight=(
                    read_array(f"{prefix}.attention.self_attention.query.weight")
                    if kind == "local"
                    else None
                ),
                key_weight=(
                    read_array(f"{prefix}.attention.self_attention.key.weight")
                    if kind == "local"
                    else None
                ),
                query_key_weight=(
                    read_array(f"{prefix}.attention.self_attention.query_key.weight")
                    if kind == "lsh"
                    else None
                ),
                value_weight=read_array(f"{prefix}.attention.self_attention.value.weight"),
                attn_out_weight=read_array(f"{prefix}.attention.output.dense.weight"),
                ff_ln_weight=read_array(f"{prefix}.feed_forward.layer_norm.weight"),
                ff_ln_bias=read_array(f"{prefix}.feed_forward.layer_norm.bias"),
                ff_dense_weight=read_array(f"{prefix}.feed_forward.dense.dense.weight"),
                ff_dense_bias=read_array(f"{prefix}.feed_forward.dense.dense.bias"),
                ff_out_weight=read_array(f"{prefix}.feed_forward.output.dense.weight"),
                ff_out_bias=read_array(f"{prefix}.feed_forward.output.dense.bias"),
            )
        )

    return ReformerWeights(
        word_embeddings=read_array("reformer.embeddings.word_embeddings.weight"),
        axial_pos_0=axial_pos_0,
        axial_pos_1=axial_pos_1,
        pos_embeddings=pos_embeddings,
        layers=tuple(layers),
        final_ln_weight=read_array("reformer.encoder.layer_norm.weight"),
        final_ln_bias=read_array("reformer.encoder.layer_norm.bias"),
        lm_head_weight=read_array("lm_head.decoder.weight"),
    )
