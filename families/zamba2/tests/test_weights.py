# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import numpy as np
import pytest

from families.zamba2.config import read_config, tensor_shapes
from families.zamba2.weights import load_weights

torch = pytest.importorskip("torch")
save_file = pytest.importorskip("safetensors.torch").save_file


def _tiny_config():
    return read_config(
        {
            "model_type": "zamba2",
            "architectures": ["Zamba2ForCausalLM"],
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "num_hidden_layers": 4,
            "layers_block_type": ["mamba", "hybrid", "mamba", "hybrid"],
            "num_mem_blocks": 2,
            "adapter_rank": 4,
            "mamba_d_state": 4,
            "mamba_d_conv": 4,
            "mamba_expand": 2,
            "mamba_ngroups": 2,
            "n_mamba_heads": 4,
            "max_position_embeddings": 64,
            "use_mem_rope": True,
        },
        requested_capacity=32,
    )


def _write_single_shard(root: Path, shapes: dict[str, tuple[int, ...]], overrides=None) -> None:
    tensors = {
        name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape in shapes.items()
    }
    if overrides:
        tensors.update(overrides)
    save_file(tensors, str(root / "model.safetensors"))


def test_load_weights_preserves_bf16_bits(tmp_path: Path) -> None:
    cfg = _tiny_config()
    shapes = tensor_shapes(cfg)
    sentinel = torch.full((32, 16), 1.5, dtype=torch.bfloat16)
    _write_single_shard(tmp_path, shapes, {"model.embed_tokens.weight": sentinel})
    loaded = load_weights(tmp_path, shapes)
    assert set(loaded.keys()) == set(shapes.keys())
    assert loaded["model.embed_tokens.weight"].dtype == np.uint16
    assert np.array_equal(loaded["model.embed_tokens.weight"], sentinel.view(torch.uint16).numpy())


def test_load_weights_rejects_wrong_dtype_or_shape(tmp_path: Path) -> None:
    cfg = _tiny_config()
    shapes = tensor_shapes(cfg)
    _write_single_shard(
        tmp_path,
        shapes,
        {"model.final_layernorm.weight": torch.ones((16,), dtype=torch.float32)},
    )
    with pytest.raises(ValueError, match="must be BF16"):
        load_weights(tmp_path, shapes)

    _write_single_shard(
        tmp_path,
        shapes,
        {"model.final_layernorm.weight": torch.ones((8,), dtype=torch.bfloat16)},
    )
    with pytest.raises(ValueError, match="must be BF16 with shape"):
        load_weights(tmp_path, shapes)


def test_load_weights_rejects_nonfinite_ssm_parameters(tmp_path: Path) -> None:
    cfg = _tiny_config()
    shapes = tensor_shapes(cfg)
    bad = torch.tensor([0.0, float("inf"), 0.0, 0.0], dtype=torch.bfloat16)
    _write_single_shard(tmp_path, shapes, {"model.layers.0.mamba.A_log": bad})
    with pytest.raises(ValueError, match="non-finite"):
        load_weights(tmp_path, shapes)


def test_load_weights_rejects_bad_shard_filename(tmp_path: Path) -> None:
    cfg = _tiny_config()
    shapes = tensor_shapes(cfg)
    index = {"weight_map": {name: "../escape.safetensors" for name in shapes}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid Zamba2 shard filename"):
        load_weights(tmp_path, shapes)
