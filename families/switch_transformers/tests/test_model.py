# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from families.switch_transformers.model import build, build_engine, relative_buckets, resolve
from tensorrt_model_connect import BuildRequest
from tools.variant_coverage import covers_variant


def _config(root):
    cfg = {
        "model_type": "switch_transformers",
        "architectures": ["SwitchTransformersForConditionalGeneration"],
        "d_model": 768,
        "num_heads": 12,
        "d_kv": 64,
        "d_ff": 3072,
        "num_layers": 12,
        "vocab_size": 32128,
        "num_experts": 8,
        "expert_capacity": 64,
        "encoder_sparse_step": 2,
        "num_sparse_encoder_layers": 6,
        "is_gated_act": False,
        "dense_act_fn": "relu",
        "feed_forward_proj": "relu",
        "router_dtype": "float32",
        "num_selected_experts": 1,
        "relative_attention_num_buckets": 32,
        "relative_attention_max_distance": 128,
        "layer_norm_epsilon": 1e-6,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_profile_is_bounded_by_single_expert_capacity(tmp_path):
    cfg = _config(tmp_path)
    assert resolve(tmp_path)["max_sequence_length"] == 64
    cfg["expert_capacity"] = 13
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert resolve(tmp_path)["max_sequence_length"] == 13
    with pytest.raises(ValueError, match="capacity"):
        resolve(tmp_path, 14)


def test_relative_buckets_match_independent_switch_reference():
    import torch
    from transformers.models.switch_transformers.modeling_switch_transformers import (
        SwitchTransformersAttention,
    )

    offsets = np.arange(-512, 513)
    expected = SwitchTransformersAttention._relative_position_bucket(
        torch.tensor(offsets), bidirectional=True, num_buckets=32, max_distance=128
    ).numpy()
    np.testing.assert_array_equal(relative_buckets(offsets, 32, 128), expected)


@pytest.mark.parametrize("maximum", [0, 65, True, 4.5])
def test_over_capacity_and_invalid_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"is_gated_act": True},
        {"dense_act_fn": "gelu"},
        {"num_selected_experts": 2},
        {"router_dtype": "bfloat16"},
        {"router_bias": True},
        {"num_sparse_encoder_layers": 5},
        {"layer_norm_epsilon": 0},
        {"expert_capacity": 0},
    ],
)
def test_unsupported_expert_and_encoder_semantics_are_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    cfg.update(changes)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "bf16"},
        {"backend": "trt_rtx"},
        {"task": "text_generation"},
        {"max_batch_size": 2},
        {"quantization": "fp8"},
        {"dynamic_kv_cache": True},
        {"image_height": 224},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "switch_transformers", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def tiny_checkpoint(seed=0):
    """Random weights of a 2-block Switch encoder whose second block has 4 experts."""
    rng = np.random.default_rng(seed)
    width, heads, head_dim, inner, vocab, experts, buckets = 32, 4, 8, 64, 50, 4, 8
    config = {
        "d_model": width,
        "num_heads": heads,
        "d_kv": head_dim,
        "d_ff": inner,
        "num_layers": 2,
        "vocab_size": vocab,
        "num_experts": experts,
        "expert_capacity": 16,
        "encoder_sparse_step": 2,
        "relative_attention_num_buckets": buckets,
        "relative_attention_max_distance": 16,
        "layer_norm_epsilon": 1e-6,
        "max_sequence_length": 16,
    }
    shapes = {
        "shared.weight": (vocab, width),
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight": (buckets, heads),
        "encoder.block.0.layer.1.mlp.wi.weight": (inner, width),
        "encoder.block.0.layer.1.mlp.wo.weight": (width, inner),
        "encoder.block.1.layer.1.mlp.router.classifier.weight": (experts, width),
    }
    for block in range(2):
        for name in ("q", "k", "v", "o"):
            shapes[f"encoder.block.{block}.layer.0.SelfAttention.{name}.weight"] = (width, width)
    for expert in range(experts):
        prefix = f"encoder.block.1.layer.1.mlp.experts.expert_{expert}"
        shapes[prefix + ".wi.weight"] = (inner, width)
        shapes[prefix + ".wo.weight"] = (width, inner)
    weights = {
        name: (rng.standard_normal(shape) * 0.2).astype(np.float32)
        for name, shape in shapes.items()
    }
    norms = ["encoder.final_layer_norm"] + [
        f"encoder.block.{block}.layer.{sub}.layer_norm" for block in range(2) for sub in range(2)
    ]
    for name in norms:
        weights[name + ".weight"] = (1 + rng.standard_normal(width) * 0.1).astype(np.float32)
    return weights, config


def run_plan(plan, ids):
    torch = pytest.importorskip("torch")
    import tensorrt as trt

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    assert engine.get_tensor_dtype("last_hidden_state") == trt.float32
    context = engine.create_execution_context()
    buffers = {
        "input_ids": torch.tensor([ids], dtype=torch.int32, device="cuda"),
        "position_ids": torch.arange(len(ids), dtype=torch.int32, device="cuda"),
    }
    context.set_input_shape("input_ids", (1, len(ids)))
    context.set_input_shape("position_ids", (len(ids),))
    buffers["last_hidden_state"] = torch.empty(
        tuple(context.get_tensor_shape("last_hidden_state")), device="cuda"
    )
    for name, value in buffers.items():
        context.set_tensor_address(name, value.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return buffers["last_hidden_state"][0].cpu().numpy()


@pytest.mark.gpu
@covers_variant(precision="fp16")
@covers_variant(precision="fp32")
def test_fp16_engine_matches_fp32_engine():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    weights, config = tiny_checkpoint()
    ids = [3, 17, 0, 49, 8, 8, 21, 5, 30]
    reference = run_plan(build_engine(weights, config, precision="fp32"), ids)
    half = run_plan(build_engine(weights, config, precision="fp16"), ids)
    assert np.isfinite(half).all()
    cosine = (reference * half).sum(-1) / (
        np.linalg.norm(reference, axis=-1) * np.linalg.norm(half, axis=-1)
    )
    assert cosine.min() > 0.999


def test_other_engine_precisions_are_refused():
    weights, config = tiny_checkpoint()
    with pytest.raises(ValueError, match="builds"):
        build_engine(weights, config, precision="int8")
