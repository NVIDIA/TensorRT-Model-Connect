# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
from pathlib import Path

import pytest

from families.nanbeige.config import read_config, read_json, tensor_shapes


def _nanbeige43_3b_raw() -> dict:
    return {
        "architectures": ["NanbeigeForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 166100,
        "eos_token_id": 166101,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 3072,
        "intermediate_size": 10752,
        "max_position_embeddings": 524288,
        "model_type": "nanbeige",
        "num_attention_heads": 48,
        "num_hidden_layers": 22,
        "num_key_value_heads": 8,
        "num_loops": 2,
        "pretraining_tp": 1,
        "rms_norm_eps": 1e-05,
        "rope_scaling": None,
        "rope_theta": 120000000.0,
        "skip_loop_final_norm": False,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": 166144,
    }


def test_reads_nanbeige43_3b_config_and_matches_201_tensors() -> None:
    cfg = read_config(_nanbeige43_3b_raw(), None)
    assert cfg.width == 3072
    assert cfg.intermediate == 10752
    assert cfg.heads == 48
    assert cfg.kv_heads == 8
    assert cfg.head_dim == 128
    assert cfg.query_width == 6144
    assert cfg.kv_width == 1024
    assert cfg.layers == 22
    assert cfg.num_loops == 2
    assert cfg.kv_layers == 44
    assert cfg.skip_loop_final_norm is False
    assert cfg.vocab == 166144
    assert cfg.capacity == 4096
    assert cfg.bos == 166100
    assert cfg.eos == 166101
    assert cfg.epsilon == 1e-5
    assert cfg.theta == 120000000.0
    assert cfg.tie_word_embeddings is False

    shapes = tensor_shapes(cfg)
    assert len(shapes) == 201
    assert shapes["lm_head.weight"] == (166144, 3072)
    assert shapes["model.embed_tokens.weight"] == (166144, 3072)
    assert shapes["model.norm.weight"] == (3072,)
    assert shapes["model.layers.0.self_attn.q_proj.weight"] == (6144, 3072)
    assert shapes["model.layers.0.self_attn.k_proj.weight"] == (1024, 3072)
    assert shapes["model.layers.21.mlp.down_proj.weight"] == (3072, 10752)


def test_tied_embeddings_and_skip_loop_final_norm_and_loop_loss_weights() -> None:
    raw = _nanbeige43_3b_raw()
    raw["tie_word_embeddings"] = True
    raw["skip_loop_final_norm"] = True
    raw["loop_loss_weights"] = [0.25, 0.5]
    raw["num_hidden_layers"] = 2
    cfg = read_config(raw, 256)
    assert cfg.num_loops == 3
    assert cfg.kv_layers == 6
    assert cfg.skip_loop_final_norm is True
    assert cfg.tie_word_embeddings is True
    assert cfg.capacity == 256
    shapes = tensor_shapes(cfg)
    assert "lm_head.weight" not in shapes
    assert len(shapes) == 2 + 2 * 9


def test_defaults_head_dim_when_omitted() -> None:
    raw = _nanbeige43_3b_raw()
    raw.pop("head_dim")
    cfg = read_config(raw, 128)
    assert cfg.head_dim == 3072 // 48


def test_rejects_rope_parameters_and_rope_scaling() -> None:
    for field, value in (
        ("rope_parameters", {"rope_type": "default", "rope_theta": 500000.0}),
        ("rope_parameters", {"rope_type": "default"}),
        ("rope_scaling", {"type": "default"}),
    ):
        raw = copy.deepcopy(_nanbeige43_3b_raw())
        raw[field] = value
        with pytest.raises(ValueError, match=field):
            read_config(raw, 64)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d.update(model_type="llama"),
        lambda d: d.update(architectures=["LlamaForCausalLM"]),
        lambda d: d.update(quantization_config={"quant_method": "fp8"}),
        lambda d: d.update(hidden_act="gelu"),
        lambda d: d.update(attention_bias=True),
        lambda d: d.update(pretraining_tp=2),
        lambda d: d.update(rope_scaling={"type": "linear", "factor": 2.0}),
        lambda d: d.update(
            rope_scaling={"type": "default"}, rope_parameters={"rope_type": "default"}
        ),
        lambda d: d.update(num_key_value_heads=7),
        lambda d: d.update(head_dim=63),
        lambda d: d.update(num_loops=0),
        lambda d: d.update(num_loops=17),
        lambda d: d.update(num_hidden_layers=100, num_loops=3),
        lambda d: d.update(loop_loss_weights=[float("nan")]),
        lambda d: d.update(bos_token_id=166144),
        lambda d: d.update(eos_token_id=-1),
        lambda d: d.update(rms_norm_eps=0.0),
        lambda d: d.update(rope_theta=10**400),
        lambda d: d.update(rms_norm_eps=10**400),
        lambda d: d.update(skip_loop_final_norm="yes"),
    ],
)
def test_rejects_invalid_nanbeige_configs(mutation) -> None:
    raw = copy.deepcopy(_nanbeige43_3b_raw())
    mutation(raw)
    with pytest.raises(ValueError):
        read_config(raw, None)


def test_accepts_large_integer_loop_loss_weights_without_float_overflow() -> None:
    raw = _nanbeige43_3b_raw()
    raw["loop_loss_weights"] = [10**400]
    cfg = read_config(raw, 64)
    assert cfg.num_loops == 2


def test_read_json_rejects_duplicate_keys(tmp_path: Path) -> None:
    bad = tmp_path / "config.json"
    bad.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="Repeated JSON key"):
        read_json(bad)
