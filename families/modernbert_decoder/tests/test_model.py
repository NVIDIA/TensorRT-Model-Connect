# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from families.modernbert_decoder.model import build, build_engine, resolve
from tensorrt_model_connect import BuildRequest
from tools.variant_coverage import covers_variant


def _config(root):
    cfg = dict(
        model_type="modernbert-decoder",
        architectures=["ModernBertDecoderForCausalLM"],
        hidden_activation="gelu",
        hidden_size=768,
        intermediate_size=1152,
        num_hidden_layers=22,
        num_attention_heads=12,
        vocab_size=50368,
        max_position_embeddings=7999,
        local_attention=128,
        global_attn_every_n_layers=3,
        norm_eps=1e-5,
        global_rope_theta=160000.0,
        local_rope_theta=160000.0,
    )
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_alternating_attention_and_window_crossing_profile(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["max_sequence_length"] == 192
    assert cfg["layer_types"][:4] == [
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ]
    assert resolve(tmp_path, 7999)["max_sequence_length"] == 7999


@pytest.mark.parametrize("maximum", [0, 8000, True, 1.5])
def test_invalid_sequence_profile_is_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_activation": "silu"},
        {"norm_bias": True},
        {"attention_bias": True},
        {"mlp_bias": True},
        {"num_attention_heads": 7},
        {"local_attention": 1},
        {"layer_types": ["full_attention"]},
        {"norm_eps": 0},
        {"rope_scaling": {"rope_type": "dynamic", "factor": 2}},
    ],
)
def test_unsupported_attention_topologies_are_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(cfg, **changes)))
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
def test_unsupported_build_requests_fail_before_loading_weights(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "modernbert_decoder", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def tiny_checkpoint(seed=0):
    """Random weights of a 3-layer decoder: one full and two sliding-window layers."""
    rng = np.random.default_rng(seed)
    width, inner, vocab, layers = 32, 48, 40, 3
    config = {
        "hidden_size": width,
        "intermediate_size": inner,
        "num_hidden_layers": layers,
        "num_attention_heads": 4,
        "vocab_size": vocab,
        "max_sequence_length": 16,
        "local_attention": 8,
        "norm_eps": 1e-5,
        "global_rope_theta": 160000.0,
        "local_rope_theta": 10000.0,
        "layer_types": ["full_attention", "sliding_attention", "sliding_attention"],
    }
    shapes = {"model.embeddings.tok_embeddings.weight": (vocab, width)}
    norms = ["model.embeddings.norm", "model.final_norm"]
    for index in range(layers):
        prefix = f"model.layers.{index}"
        for name in ("q_proj", "k_proj", "v_proj", "Wo"):
            shapes[f"{prefix}.attn.{name}.weight"] = (width, width)
        shapes[f"{prefix}.mlp.Wi.weight"] = (2 * inner, width)
        shapes[f"{prefix}.mlp.Wo.weight"] = (width, inner)
        norms += [f"{prefix}.mlp_norm"] + ([f"{prefix}.attn_norm"] if index else [])
    weights = {
        name: (rng.standard_normal(shape) * 0.2).astype(np.float32)
        for name, shape in shapes.items()
    }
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
    ids = [3, 17, 0, 39, 8, 8, 21, 5, 30, 2, 11, 12]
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
        build_engine(weights, config, precision="bf16")
