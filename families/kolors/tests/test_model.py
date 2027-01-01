# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from families.kolors.model import build, build_engine, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    (root / "text_encoder").mkdir(exist_ok=True)
    cfg = dict(
        model_type="chatglm",
        architectures=["ChatGLMModel"],
        rmsnorm=True,
        multi_query_attention=True,
        add_qkv_bias=True,
        post_layer_norm=True,
        original_rope=True,
        hidden_size=4096,
        ffn_hidden_size=13696,
        kv_channels=128,
        num_attention_heads=32,
        multi_query_group_num=2,
        num_layers=28,
        seq_length=32768,
        padded_vocab_size=65024,
        layernorm_epsilon=1e-5,
    )
    (root / "model_index.json").write_text(
        json.dumps(dict(_class_name="KolorsPipeline", text_encoder=["kolors", "ChatGLMModel"]))
    )
    (root / "text_encoder/config.json").write_text(json.dumps(cfg))
    return cfg


def test_complete_mqa_encoder_and_partial_rotary_metadata(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["num_layers"] == 28 and cfg["num_key_value_heads"] == 2
    assert cfg["rotary_dim"] == 64 and cfg["head_dim"] == 128
    assert cfg["max_sequence_length"] == 64


@pytest.mark.parametrize(
    "changes",
    [
        {"rmsnorm": False},
        {"multi_query_attention": False},
        {"original_rope": False},
        {"add_bias_linear": True},
        {"post_layer_norm": False},
        {"kv_channels": 64},
        {"multi_query_group_num": 3},
        {"layernorm_epsilon": 0},
    ],
)
def test_incompatible_component_metadata_is_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    (tmp_path / "text_encoder/config.json").write_text(json.dumps(dict(cfg, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize("maximum", [0, 32769, True, 1.5])
def test_profile_respects_position_capacity(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "bf16"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"task": "text_to_image"},
        {"quantization": "fp8"},
        {"precision": "fp16", "quantization": "nvfp4"},
        {"image_height": 512},
    ],
)
def test_unsupported_requests_fail_before_loading(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "kolors", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def tiny_encoder(layers=2):
    """Random weights and resolved metadata of a 2-layer multi-query ChatGLM encoder."""
    rng = np.random.default_rng(0)
    cfg = dict(
        hidden_size=64,
        ffn_hidden_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=8,
        num_layers=layers,
        layernorm_epsilon=1e-5,
        rope_theta=10000.0,
        max_sequence_length=16,
    )

    def normal(*shape, scale=0.1):
        return (scale * rng.standard_normal(shape)).astype(np.float32)

    weights = {
        "embedding.word_embeddings.weight": normal(128, 64, scale=1.0),
        "encoder.final_layernorm.weight": 1 + normal(64),
    }
    for layer in range(layers):
        prefix = f"encoder.layers.{layer}."
        weights[prefix + "input_layernorm.weight"] = 1 + normal(64)
        weights[prefix + "post_attention_layernorm.weight"] = 1 + normal(64)
        for name, rows in (("q", 64), ("k", 32), ("v", 32)):
            weights[prefix + f"self_attention.{name}_proj.weight"] = normal(rows, 64)
            weights[prefix + f"self_attention.{name}_proj.bias"] = normal(rows)
        weights[prefix + "self_attention.o_proj.weight"] = normal(64, 64)
        weights[prefix + "mlp.dense_h_to_4h.weight"] = normal(192, 64)
        weights[prefix + "mlp.dense_4h_to_h.weight"] = normal(64, 96)
    return weights, cfg


def run_engine(plan, ids):
    """Features ``[len(ids), hidden]`` of one sequence."""
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    tokens = torch.tensor([ids], dtype=torch.int32, device="cuda")
    positions = torch.arange(len(ids), dtype=torch.int32, device="cuda")[None]
    width = engine.get_tensor_shape("last_hidden_state")[-1]
    output = torch.empty((1, len(ids), width), dtype=torch.float32, device="cuda")
    for name, value in (("input_ids", tokens), ("position_ids", positions)):
        context.set_input_shape(name, tuple(value.shape))
        context.set_tensor_address(name, value.data_ptr())
    context.set_tensor_address("last_hidden_state", output.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return output[0].cpu().numpy()


@pytest.mark.gpu
def test_fp16_encoder_matches_fp32_encoder():
    weights, cfg = tiny_encoder()
    ids = [3, 0, 17, 99, 127, 64, 5, 8, 21, 34, 55, 89]
    reference = run_engine(build_engine(weights, cfg, precision="fp32"), ids)
    plan = build_engine(weights, cfg, precision="fp16")
    actual = run_engine(plan, ids)
    assert np.isfinite(actual).all()
    # fp16 weights, projections and attention; FP32 residual stream and norms.
    assert np.linalg.norm(actual - reference) / np.linalg.norm(reference) < 0.01
    with pytest.raises(ValueError, match="precision"):
        build_engine(weights, cfg, precision="bf16")
