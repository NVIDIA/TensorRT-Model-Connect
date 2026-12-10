# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and validate native FP32 PLBART PyTorch checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .config import Config


ENCODER_EMBEDDING = "model.encoder.embed_tokens.weight"
DECODER_EMBEDDING = "model.decoder.embed_tokens.weight"
SHARED_EMBEDDING = "model.shared.weight"
LM_HEAD = "lm_head.weight"
FINAL_LOGITS_BIAS = "final_logits_bias"

_EMBEDDING_KEYS = (SHARED_EMBEDDING, ENCODER_EMBEDDING, DECODER_EMBEDDING, LM_HEAD)


def _open_torch_checkpoint(directory: Path) -> dict[str, torch.Tensor]:
    """Open pytorch_model.bin; PLBART checkpoint loading requires torch."""
    path = directory / "pytorch_model.bin"
    if not path.is_file():
        raise ValueError(f"PLBART checkpoint is missing pytorch_model.bin in {directory}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("PLBART pytorch_model.bin must contain a state dictionary")
    return state


def weight_shapes(config: Config) -> dict[str, tuple[int, ...]]:
    width = config.d_model
    positions = (config.max_position_embeddings + 2, width)
    shapes: dict[str, tuple[int, ...]] = {
        "model.encoder.embed_positions.weight": positions,
        "model.decoder.embed_positions.weight": positions,
        "model.encoder.layernorm_embedding.weight": (width,),
        "model.encoder.layernorm_embedding.bias": (width,),
        "model.decoder.layernorm_embedding.weight": (width,),
        "model.decoder.layernorm_embedding.bias": (width,),
    }
    for tower, layers, ffn, attentions in (
        ("encoder", config.encoder_layers, config.encoder_ffn, ("self_attn",)),
        ("decoder", config.decoder_layers, config.decoder_ffn, ("self_attn", "encoder_attn")),
    ):
        for index in range(layers):
            layer = f"model.{tower}.layers.{index}"
            for name in attentions:
                for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    shapes[f"{layer}.{name}.{projection}.weight"] = (width, width)
                    shapes[f"{layer}.{name}.{projection}.bias"] = (width,)
            for name in (*attentions, "final"):
                for field in ("weight", "bias"):
                    shapes[f"{layer}.{name}_layer_norm.{field}"] = (width,)
            shapes[f"{layer}.fc1.weight"] = (ffn, width)
            shapes[f"{layer}.fc1.bias"] = (ffn,)
            shapes[f"{layer}.fc2.weight"] = (width, ffn)
            shapes[f"{layer}.fc2.bias"] = (width,)
    return shapes


def _validate_tensor(name: str, tensor: object, expected_shape: tuple[int, ...]) -> np.ndarray:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"PLBART {name} is not a tensor")
    if tensor.dtype != torch.float32 or tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"PLBART {name} must be float32 with shape {expected_shape}, "
            f"got {tensor.dtype} with shape {tuple(tensor.shape)}"
        )
    array = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"PLBART {name} contains non-finite weights")
    return array


def load_weights(directory: Path, config: Config) -> dict[str, np.ndarray]:
    state = _open_torch_checkpoint(directory)
    names = set(state.keys())
    expected = weight_shapes(config)
    vocab_shape = (config.vocab_size, config.d_model)

    if config.tie_word_embeddings:
        present_embeddings = [key for key in _EMBEDDING_KEYS if key in names]
        if not present_embeddings:
            raise ValueError(f"PLBART checkpoint is missing {SHARED_EMBEDDING}")
        for key in present_embeddings:
            expected[key] = vocab_shape
    else:
        for key in (ENCODER_EMBEDDING, DECODER_EMBEDDING, LM_HEAD):
            expected[key] = vocab_shape
        if SHARED_EMBEDDING in names:
            expected[SHARED_EMBEDDING] = vocab_shape

    if FINAL_LOGITS_BIAS in names:
        expected[FINAL_LOGITS_BIAS] = (1, config.vocab_size)

    missing = expected.keys() - names
    unexpected = names - expected.keys()
    if missing or unexpected:
        raise ValueError(
            f"Unexpected PLBART tensor set: missing {sorted(missing)}, extra {sorted(unexpected)}"
        )

    tensors = {key: _validate_tensor(key, state[key], shape) for key, shape in expected.items()}

    if config.tie_word_embeddings:
        canonical = tensors[present_embeddings[0]]
        for key in present_embeddings[1:]:
            if not np.array_equal(canonical, tensors[key]):
                raise ValueError(f"PLBART {key} differs from the tied embedding")
        tensors[ENCODER_EMBEDDING] = canonical
        tensors[DECODER_EMBEDDING] = canonical
        tensors[LM_HEAD] = canonical
        tensors.pop(SHARED_EMBEDDING, None)
    else:
        tensors.pop(SHARED_EMBEDDING, None)

    if FINAL_LOGITS_BIAS not in tensors:
        tensors[FINAL_LOGITS_BIAS] = np.zeros((1, config.vocab_size), dtype=np.float32)

    return tensors
