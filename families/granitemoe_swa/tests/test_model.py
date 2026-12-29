# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.granitemoe_swa.model import build, build_engine, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = dict(
        model_type="granitemoe_swa",
        architectures=["GraniteMoeSWAForCausalLM"],
        hidden_act="silu",
        hidden_size=1280,
        intermediate_size=512,
        num_hidden_layers=28,
        num_attention_heads=20,
        num_key_value_heads=4,
        vocab_size=100352,
        max_position_embeddings=8192,
        sliding_window=128,
        layer_types=["full_attention", "sliding_attention", "sliding_attention"] * 9
        + ["full_attention"],
        rms_norm_eps=1e-5,
        embedding_multiplier=12,
        residual_multiplier=0.26,
        attention_multiplier=0.015625,
        rope_parameters=dict(rope_type="default", rope_theta=10000),
        num_local_experts=48,
        num_experts_per_tok=4,
        shared_intermediate_size=1280,
    )
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_checkpoint_scaling_and_window_order_are_preserved(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["max_sequence_length"] == 192
    assert cfg["attention_multiplier"] == 1 / 64
    assert cfg["attention_windows"][:3] == [None, 128, 128]
    assert cfg["head_dim"] == 64


@pytest.mark.parametrize("maximum", [0, 8193, True, 1.5])
def test_invalid_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_act": "gelu"},
        {"attention_bias": True},
        {"num_key_value_heads": 3},
        {"attention_multiplier": 0},
        {"embedding_multiplier": float("inf")},
        {"layer_types": ["full_attention"]},
        {"layer_rope_theta": [0] * 24},
        {"sliding_window": 0},
        {"num_experts_per_tok": 49},
        {"shared_intermediate_size": -1},
        {"rope_parameters": dict(rope_type="linear", rope_theta=10000)},
    ],
)
def test_incompatible_topology_or_scaling_is_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(cfg, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"task": "text_generation"},
        {"backend": "trt_rtx"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"image_height": 224},
        {"quantization": "fp8"},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "granitemoe_swa", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def _tiny_config(root):
    cfg = _config(root)
    cfg.update(
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=97,
        sliding_window=4,
        layer_types=["full_attention", "sliding_attention", "sliding_attention"],
        max_position_embeddings=64,
        num_local_experts=6,
        num_experts_per_tok=2,
        shared_intermediate_size=48,
    )
    (root / "config.json").write_text(json.dumps(cfg))
    return resolve(root, 16)


def _tiny_weights(cfg, seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    width, inner, shared = (
        cfg["hidden_size"],
        cfg["intermediate_size"],
        cfg["shared_intermediate_size"],
    )
    experts = cfg["num_local_experts"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]

    def normal(*shape, scale=0.1):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    weights = {
        "embed_tokens.weight": normal(cfg["vocab_size"], width, scale=0.5),
        "norm.weight": 1 + normal(width),
    }
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"layers.{layer}"
        weights.update(
            {
                f"{prefix}.input_layernorm.weight": 1 + normal(width),
                f"{prefix}.post_attention_layernorm.weight": 1 + normal(width),
                f"{prefix}.self_attn.q_proj.weight": normal(width, width),
                f"{prefix}.self_attn.k_proj.weight": normal(kv, width),
                f"{prefix}.self_attn.v_proj.weight": normal(kv, width),
                f"{prefix}.self_attn.o_proj.weight": normal(width, width),
                f"{prefix}.self_attn.sinks": normal(cfg["num_attention_heads"], scale=1.0),
                f"{prefix}.block_sparse_moe.router.weight": normal(experts, width, scale=1.0),
                f"{prefix}.block_sparse_moe.experts.gate_up_proj": normal(
                    experts, 2 * inner, width
                ),
                f"{prefix}.block_sparse_moe.experts.down_proj": normal(experts, width, inner),
                f"{prefix}.shared_mlp.input_linear.weight": normal(2 * shared, width),
                f"{prefix}.shared_mlp.output_linear.weight": normal(width, shared),
            }
        )
    return weights


def _run(plan, ids):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    tokens = torch.tensor([ids], dtype=torch.int32, device="cuda")
    positions = torch.arange(len(ids), dtype=torch.int32, device="cuda")
    context.set_input_shape("input_ids", tuple(tokens.shape))
    context.set_input_shape("position_ids", tuple(positions.shape))
    assert engine.get_tensor_dtype("last_hidden_state") == trt.float32
    output = torch.empty(tuple(context.get_tensor_shape("last_hidden_state")), device="cuda")
    for name, tensor in (
        ("input_ids", tokens),
        ("position_ids", positions),
        ("last_hidden_state", output),
    ):
        context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return output[0].cpu().numpy()


@pytest.mark.gpu
@pytest.mark.trt
def test_bf16_engine_tracks_the_fp32_engine(tmp_path):
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cfg = _tiny_config(tmp_path)
    weights = _tiny_weights(cfg)
    ids = [5, 17, 96, 0, 42, 42, 8, 63, 1, 30]
    exact = _run(build_engine(weights, cfg, precision="fp32"), ids)
    half = _run(build_engine(weights, cfg, precision="bf16"), ids)
    assert exact.shape == half.shape == (len(ids), cfg["hidden_size"])
    assert np.isfinite(half).all()
    cosine = (exact * half).sum(-1) / (
        np.linalg.norm(exact, axis=-1) * np.linalg.norm(half, axis=-1)
    )
    assert cosine.min() > 0.99
