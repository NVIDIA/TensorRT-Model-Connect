# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniCPM5 MoE checkpoint mapping contracts."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

if importlib.util.find_spec("tensorrt") is None:
    sys.modules["tensorrt"] = types.ModuleType("tensorrt")

from families.minicpm5_moe.model import (
    _MiniCPM5MoeModel,
    _add_checkpoint_notices,
    _gather_topk_scores,
)
from families.minicpm5_moe.config import ModelConfig


def test_bundle_carries_family_and_checkpoint_notices(tmp_path: Path) -> None:
    class Writer:
        sections: dict[str, bytes]

        def __init__(self) -> None:
            self.sections = {}

        def add_bytes(self, name: str, data: bytes) -> None:
            self.sections[name] = data

    (tmp_path / "README.md").write_bytes(b"checkpoint provenance")
    (tmp_path / "LICENSE").write_bytes(b"checkpoint license")
    writer = Writer()

    _add_checkpoint_notices(writer, tmp_path)

    assert (
        writer.sections["notices/minicpm5_moe.txt"]
        == (Path(__file__).parents[1] / "NOTICE").read_bytes()
    )
    assert writer.sections["notices/checkpoint/README.md"] == b"checkpoint provenance"
    assert writer.sections["notices/checkpoint/LICENSE"] == b"checkpoint license"


def test_topk_router_score_gather_preserves_row_batches() -> None:
    class Gather:
        num_elementwise_dims = 0

        def get_output(self, index: int) -> str:
            assert index == 0
            return "selected_scores"

    class Network:
        layer: Gather

        def add_gather(self, scores: str, indices: str, axis: int) -> Gather:
            assert (scores, indices, axis) == ("scores", "indices", 1)
            self.layer = Gather()
            return self.layer

    network = Network()

    assert _gather_topk_scores(network, "scores", "indices") == "selected_scores"
    assert network.layer.num_elementwise_dims == 1


def test_q_projection_splits_interleaved_per_head_gate_channels(tmp_path: Path) -> None:
    hidden = 8
    vocab = 5
    q_projection = np.arange(64, dtype=np.float32).reshape(8, hidden)
    tensors = {
        "model.embed_tokens.weight": np.ones((vocab, hidden), dtype=np.float32),
        "model.norm.weight": np.ones(hidden, dtype=np.float32),
        "lm_head.weight": np.ones((vocab, hidden), dtype=np.float32),
    }
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        tensors[f"{prefix}.input_layernorm.weight"] = np.ones(hidden, dtype=np.float32)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = np.ones(hidden, dtype=np.float32)
        tensors[f"{prefix}.self_attn.q_proj.weight"] = q_projection
        tensors[f"{prefix}.self_attn.k_proj.weight"] = np.ones((2, hidden), dtype=np.float32)
        tensors[f"{prefix}.self_attn.v_proj.weight"] = np.ones((2, hidden), dtype=np.float32)
        tensors[f"{prefix}.self_attn.o_proj.weight"] = np.ones((hidden, 4), dtype=np.float32)
    for name, shape in (
        ("gate_proj", (4, hidden)),
        ("up_proj", (4, hidden)),
        ("down_proj", (hidden, 4)),
    ):
        tensors[f"model.layers.0.mlp.{name}.weight"] = np.ones(shape, dtype=np.float32)
    tensors["model.layers.1.mlp.gate.weight"] = np.ones((3, hidden), dtype=np.float32)
    for expert in range(3):
        for name, shape in (
            ("gate_proj", (2, hidden)),
            ("up_proj", (2, hidden)),
            ("down_proj", (hidden, 2)),
        ):
            tensors[f"model.layers.1.mlp.experts.{expert}.{name}.weight"] = np.ones(
                shape, dtype=np.float32
            )
    tensors["model.layers.1.mlp.gate.e_score_correction_bias"] = np.zeros(3, dtype=np.float32)
    for name, shape in (
        ("gate_proj", (2, hidden)),
        ("up_proj", (2, hidden)),
        ("down_proj", (hidden, 2)),
    ):
        tensors[f"model.layers.1.mlp.shared_experts.{name}.weight"] = np.ones(
            shape, dtype=np.float32
        )
    config = {
        "model_type": "minicpm5_moe",
        "architectures": ["MiniCPM5MoEForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "intermediate_size": 4,
        "n_routed_experts": 3,
        "n_shared_experts": 1,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 2,
        "first_k_dense_replace": 1,
        "routed_scaling_factor": 3.66,
        "use_gated_attention": True,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(tensors, str(tmp_path / "model.safetensors"))

    weights = _MiniCPM5MoeModel().load_weights(
        str(tmp_path), ModelConfig.from_dir(tmp_path), precision="fp32"
    )

    expected_q = np.concatenate((q_projection[[0, 1]], q_projection[[4, 5]]), axis=0).T
    expected_gate = np.concatenate((q_projection[[2, 3]], q_projection[[6, 7]]), axis=0).T
    np.testing.assert_array_equal(weights["layer.0.w_q"], expected_q)
    np.testing.assert_array_equal(weights["layer.0.w_q_gate"], expected_gate)


def test_official_config_and_moe_keys_map_to_family_weights(tmp_path: Path) -> None:
    hidden = 4
    vocab = 5
    config = {
        "model_type": "minicpm5_moe",
        "architectures": ["MiniCPM5MoEForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "intermediate_size": 4,
        "n_routed_experts": 3,
        "n_shared_experts": 1,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 2,
        "first_k_dense_replace": 1,
        "routed_scaling_factor": 3.66,
        "use_gated_attention": True,
    }
    tensors = {
        "model.embed_tokens.weight": np.ones((vocab, hidden), dtype=np.float32),
        "model.norm.weight": np.ones(hidden, dtype=np.float32),
        "lm_head.weight": np.ones((vocab, hidden), dtype=np.float32),
    }
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        tensors[f"{prefix}.input_layernorm.weight"] = np.ones(hidden, dtype=np.float32)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = np.ones(hidden, dtype=np.float32)
        tensors[f"{prefix}.self_attn.q_proj.weight"] = np.ones((8, hidden), dtype=np.float32)
        tensors[f"{prefix}.self_attn.k_proj.weight"] = np.ones((2, hidden), dtype=np.float32)
        tensors[f"{prefix}.self_attn.v_proj.weight"] = np.ones((2, hidden), dtype=np.float32)
        tensors[f"{prefix}.self_attn.o_proj.weight"] = np.ones((hidden, 4), dtype=np.float32)
    for name, shape in (
        ("gate_proj", (4, hidden)),
        ("up_proj", (4, hidden)),
        ("down_proj", (hidden, 4)),
    ):
        tensors[f"model.layers.0.mlp.{name}.weight"] = np.ones(shape, dtype=np.float32)
    prefix = "model.layers.1.mlp"
    tensors[f"{prefix}.gate.weight"] = np.ones((3, hidden), dtype=np.float32)
    correction = np.array([-0.25, 0.5, 1.25], dtype=np.float32)
    tensors[f"{prefix}.gate.e_score_correction_bias"] = correction
    for expert in range(3):
        expert_prefix = f"{prefix}.experts.{expert}"
        tensors[f"{expert_prefix}.gate_proj.weight"] = np.ones((2, hidden), dtype=np.float32)
        tensors[f"{expert_prefix}.up_proj.weight"] = np.ones((2, hidden), dtype=np.float32)
        tensors[f"{expert_prefix}.down_proj.weight"] = np.ones((hidden, 2), dtype=np.float32)
    tensors[f"{prefix}.shared_experts.gate_proj.weight"] = np.ones((2, hidden), dtype=np.float32)
    tensors[f"{prefix}.shared_experts.up_proj.weight"] = np.ones((2, hidden), dtype=np.float32)
    tensors[f"{prefix}.shared_experts.down_proj.weight"] = np.ones((hidden, 2), dtype=np.float32)
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(tensors, str(tmp_path / "model.safetensors"))

    try:
        weights = _MiniCPM5MoeModel().load_weights(
            str(tmp_path), ModelConfig.from_dir(tmp_path), precision="fp32"
        )
    except (KeyError, ValueError) as error:
        raise AssertionError(f"official MiniCPM5 checkpoint layout should load: {error}") from error

    assert weights["_num_experts"] == 3
    assert weights["_mlp_only_layers"] == [0]
    assert weights["_routed_scaling_factor"] == 3.66
    np.testing.assert_array_equal(weights["layer.1.router_score_correction"], correction)
    assert weights["layer.1.shared_expert.w_gate"].shape == (hidden, 2)

    config.pop("routed_scaling_factor")
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="routed_scaling_factor"):
        _MiniCPM5MoeModel().load_weights(
            str(tmp_path), ModelConfig.from_dir(tmp_path), precision="fp32"
        )

    config["routed_scaling_factor"] = 3.66
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(
        {
            name: tensor
            for name, tensor in tensors.items()
            if not name.endswith("e_score_correction_bias")
        },
        str(tmp_path / "model.safetensors"),
    )
    with pytest.raises(ValueError, match="e_score_correction_bias"):
        _MiniCPM5MoeModel().load_weights(
            str(tmp_path), ModelConfig.from_dir(tmp_path), precision="fp32"
        )
