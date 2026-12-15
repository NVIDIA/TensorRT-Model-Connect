# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

from families.nanbeige.config import read_config, tensor_shapes
from families.nanbeige.weights import load_weights


def _tiny_cfg(tie: bool = True):
    return read_config(
        {
            "model_type": "nanbeige",
            "architectures": ["NanbeigeForCausalLM"],
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_hidden_layers": 1,
            "num_loops": 2,
            "vocab_size": 32,
            "max_position_embeddings": 64,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "tie_word_embeddings": tie,
        },
        64,
    )


def test_load_weights_single_and_sharded(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tie=True)
    shapes = tensor_shapes(cfg)
    tensors = {name: np.zeros(shape, dtype=ml_dtypes.bfloat16) for name, shape in shapes.items()}

    single_dir = tmp_path / "single"
    single_dir.mkdir()
    save_file(tensors, str(single_dir / "model.safetensors"))
    loaded = load_weights(single_dir, shapes)
    assert loaded.keys() == shapes.keys()
    assert loaded["model.embed_tokens.weight"].shape == (32, 16)
    assert loaded["model.embed_tokens.weight"].dtype.name == "uint16"

    sharded_dir = tmp_path / "sharded"
    sharded_dir.mkdir()
    names = sorted(shapes)
    split = len(names) // 2
    s1 = {k: tensors[k] for k in names[:split]}
    s2 = {k: tensors[k] for k in names[split:]}
    save_file(s1, str(sharded_dir / "model-00001-of-00002.safetensors"))
    save_file(s2, str(sharded_dir / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in s1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in s2})
    (sharded_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    loaded_sharded = load_weights(sharded_dir, shapes)
    assert loaded_sharded.keys() == shapes.keys()


def test_load_weights_rejects_wrong_dtype_and_bad_shard_name(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tie=True)
    shapes = tensor_shapes(cfg)
    tensors = {name: np.zeros(shape, dtype=ml_dtypes.bfloat16) for name, shape in shapes.items()}
    tensors["model.norm.weight"] = np.zeros(shapes["model.norm.weight"], dtype=np.float32)

    bad_dtype_dir = tmp_path / "bad_dtype"
    bad_dtype_dir.mkdir()
    save_file(tensors, str(bad_dtype_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="must be BF16"):
        load_weights(bad_dtype_dir, shapes)

    bad_shard_dir = tmp_path / "bad_shard"
    bad_shard_dir.mkdir()
    (bad_shard_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "../escape.safetensors" for k in shapes}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid Nanbeige shard filename"):
        load_weights(bad_shard_dir, shapes)


def test_builder_loads_weights_and_rope_tables_without_torch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    cfg = _tiny_cfg(tie=True)
    shapes = tensor_shapes(cfg)
    tensors = {
        name: np.full(shape, 1.5, dtype=ml_dtypes.bfloat16) for name, shape in shapes.items()
    }
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    save_file(tensors, str(ckpt / "model.safetensors"))

    loaded = load_weights(ckpt, shapes)
    assert np.array_equal(
        loaded["model.norm.weight"],
        tensors["model.norm.weight"].view(np.uint16),
    )

    try:
        from families.nanbeige.graph import _rope_tables
    except ModuleNotFoundError as exc:
        if exc.name == "tensorrt":
            return
        raise
    cos, sin = _rope_tables(cfg)
    assert cos.shape == (cfg.capacity, cfg.head_dim // 2)
    assert sin.shape == (cfg.capacity, cfg.head_dim // 2)
    assert cos.dtype == np.uint16
    assert sin.dtype == np.uint16
