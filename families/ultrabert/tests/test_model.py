# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.ultrabert.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = dict(
        model_type="ultrabert",
        architectures=["UltrabertModel"],
        hidden_act="silu",
        hidden_size=1024,
        intermediate_size=3072,
        num_hidden_layers=24,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=49160,
        rms_norm_eps=1e-6,
        attention_windows=[128, 128, None] * 8,
        rope_theta=[10000.0, 10000.0, 2560000.0] * 8,
        decision=dict(max_len=32768),
    )
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_layer_windows_and_rotary_bases_preserve_order(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["max_sequence_length"] == 192
    assert cfg["attention_windows"][:3] == [128, 128, None]
    assert cfg["rope_theta"][:3] == [10000.0, 10000.0, 2560000.0]
    assert resolve(tmp_path, 256)["max_sequence_length"] == 256


@pytest.mark.parametrize("maximum", [0, 32769, True, 1.5])
def test_invalid_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"attention_windows": [128]},
        {"attention_windows": [0] * 24},
        {"rope_theta": [10000.0]},
        {"rope_theta": [float("nan")] * 24},
        {"decision": {}},
        {"head_dim": 127},
        {"num_key_value_heads": 3},
        {"hidden_act": "gelu"},
        {"attention_bias": True},
        {"rms_norm_eps": 0},
    ],
)
def test_incompatible_layer_configuration_is_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(cfg, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "bf16"},
        {"task": "structured_decision"},
        {"backend": "trt_rtx"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"image_height": 224},
        {"quantization": "fp8"},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "ultrabert", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def _tiny_weights(cfg, seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    width, inner = cfg["hidden_size"], cfg["intermediate_size"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    shapes = {
        "self_attn.q_proj": (width, width),
        "self_attn.k_proj": (kv, width),
        "self_attn.v_proj": (kv, width),
        "self_attn.o_proj": (width, width),
        "mlp.gate_proj": (inner, width),
        "mlp.up_proj": (inner, width),
        "mlp.down_proj": (width, inner),
    }
    weights = {
        "embed_tokens.weight": rng.normal(0, 1, (cfg["vocab_size"], width)),
        "norm.weight": rng.uniform(0.5, 1.5, width),
    }
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"layers.{layer}"
        weights[prefix + ".input_layernorm.weight"] = rng.uniform(0.5, 1.5, width)
        weights[prefix + ".post_attention_layernorm.weight"] = rng.uniform(0.5, 1.5, width)
        for stem, shape in shapes.items():
            weights[f"{prefix}.{stem}.weight"] = rng.normal(0, shape[1] ** -0.5, shape)
    return {key: value.astype(np.float32) for key, value in weights.items()}


TINY = dict(
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    vocab_size=50,
    rms_norm_eps=1e-6,
    attention_windows=[2, None, 2],
    rope_theta=[10000.0, 10000.0, 160000.0],
    max_sequence_length=8,
)


def _run(plan, ids):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    tokens = torch.tensor([ids], dtype=torch.int32, device="cuda")
    positions = torch.arange(len(ids), dtype=torch.int32, device="cuda")
    output = torch.empty((1, len(ids), TINY["hidden_size"]), dtype=torch.float32, device="cuda")
    context.set_input_shape("input_ids", tuple(tokens.shape))
    context.set_input_shape("position_ids", tuple(positions.shape))
    for name, tensor in (
        ("input_ids", tokens),
        ("position_ids", positions),
        ("last_hidden_state", output),
    ):
        context.set_tensor_address(name, tensor.data_ptr())
    assert engine.get_tensor_dtype("last_hidden_state") == trt.float32
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return output[0].cpu().numpy()


@pytest.mark.gpu
def test_fp16_engine_tracks_fp32_engine_on_a_tiny_model():
    import numpy as np

    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    from families.ultrabert.model import build_engine

    weights = _tiny_weights(TINY)
    ids = [3, 0, 49, 7, 7, 12, 5]
    fp32 = _run(build_engine(weights, TINY, precision="fp32"), ids)
    fp16 = _run(build_engine(weights, TINY, precision="fp16"), ids)
    assert np.isfinite(fp16).all()
    cosine = (fp16 * fp32).sum(-1) / (np.linalg.norm(fp16, axis=-1) * np.linalg.norm(fp32, axis=-1))
    assert cosine.min() > 0.999
