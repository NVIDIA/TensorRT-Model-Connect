# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the original SqueezeBERT PyTorch checkpoint."""

from pathlib import Path

from .config import Config


PROJECTIONS = (
    ("attention.query", "hidden_size", "hidden_size", "q_groups"),
    ("attention.key", "hidden_size", "hidden_size", "k_groups"),
    ("attention.value", "hidden_size", "hidden_size", "v_groups"),
    ("post_attention.conv1d", "hidden_size", "hidden_size", "post_attention_groups"),
    ("intermediate.conv1d", "hidden_size", "intermediate_size", "intermediate_groups"),
    ("output.conv1d", "intermediate_size", "hidden_size", "output_groups"),
)


def tensor_shapes(config: Config) -> dict[str, tuple[int, ...]]:
    hidden = config.hidden_size
    shapes = {
        "embeddings.word_embeddings.weight": (config.vocab_size, hidden),
        "embeddings.position_embeddings.weight": (config.max_position_embeddings, hidden),
        "embeddings.token_type_embeddings.weight": (config.type_vocab_size, hidden),
        "embeddings.LayerNorm.weight": (hidden,),
        "embeddings.LayerNorm.bias": (hidden,),
        "pooler.dense.weight": (hidden, hidden),
        "pooler.dense.bias": (hidden,),
    }
    for index in range(config.num_hidden_layers):
        layer = f"encoder.layers.{index}."
        for name, in_key, out_key, group_key in PROJECTIONS:
            inputs = getattr(config, in_key)
            outputs = getattr(config, out_key)
            groups = getattr(config, group_key)
            shapes[f"{layer}{name}.weight"] = (outputs, inputs // groups, 1)
            shapes[f"{layer}{name}.bias"] = (outputs,)
        for name in ("post_attention.layernorm", "output.layernorm"):
            shapes[f"{layer}{name}.weight"] = (hidden,)
            shapes[f"{layer}{name}.bias"] = (hidden,)
    return shapes


def _open_torch_checkpoint(model_dir: Path) -> dict:
    """The published legacy pytorch_model.bin requires torch."""
    import torch
    from transformers.utils.import_utils import check_torch_load_is_safe

    check_torch_load_is_safe()
    return torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)


def load_weights(model_dir: Path, config: Config) -> dict:
    import torch

    state = _open_torch_checkpoint(model_dir)
    if not isinstance(state, dict):
        raise ValueError("SqueezeBERT weights must be a state dictionary")
    anchor = "embeddings.word_embeddings.weight"
    prefixes = [prefix for prefix in ("", "transformer.") if prefix + anchor in state]
    if len(prefixes) != 1:
        raise ValueError("SqueezeBERT checkpoint must have exactly one encoder prefix")
    prefix = prefixes[0]
    weights = {}
    for name, shape in tensor_shapes(config).items():
        value = state.get(prefix + name)
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise ValueError(f"missing or invalid SqueezeBERT tensor: {name}")
        if value.shape != shape or value.dtype not in {
            torch.float16,
            torch.bfloat16,
            torch.float32,
        }:
            raise ValueError(f"{name}: expected floating-point tensor with shape {shape}")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name}: checkpoint contains nonfinite values")
        weights[name] = value.detach().to(torch.float32).contiguous().numpy()
    return weights
