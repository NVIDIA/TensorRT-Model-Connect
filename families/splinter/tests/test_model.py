# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from families.splinter.model import build, build_engine, resolve
from tensorrt_model_connect import BuildRequest


HIDDEN, INTER, LAYERS, HEADS, VOCAB, POSITIONS = 64, 128, 2, 4, 16, 32
_CONFIG = {
    "model_type": "splinter",
    "architectures": ["SplinterForQuestionAnswering"],
    "hidden_size": HIDDEN,
    "num_attention_heads": HEADS,
    "num_hidden_layers": LAYERS,
    "intermediate_size": INTER,
    "vocab_size": VOCAB,
    "max_position_embeddings": POSITIONS,
    "type_vocab_size": 2,
    "layer_norm_eps": 1e-12,
}


def _weights(seed=0):
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return (rng.standard_normal(shape) * 0.05).astype(np.float32)

    weights = {
        "embeddings.word_embeddings.weight": normal(VOCAB, HIDDEN),
        "embeddings.position_embeddings.weight": normal(POSITIONS, HIDDEN),
        "embeddings.token_type_embeddings.weight": normal(2, HIDDEN),
        "embeddings.LayerNorm.weight": np.ones(HIDDEN, np.float32),
        "embeddings.LayerNorm.bias": np.zeros(HIDDEN, np.float32),
    }
    shapes = {
        "attention.self.query": (HIDDEN, HIDDEN),
        "attention.self.key": (HIDDEN, HIDDEN),
        "attention.self.value": (HIDDEN, HIDDEN),
        "attention.output.dense": (HIDDEN, HIDDEN),
        "intermediate.dense": (INTER, HIDDEN),
        "output.dense": (HIDDEN, INTER),
    }
    for layer in range(LAYERS):
        prefix = f"encoder.layer.{layer}."
        for name, shape in shapes.items():
            weights[prefix + name + ".weight"] = normal(*shape)
            weights[prefix + name + ".bias"] = normal(shape[0])
        for norm in ("attention.output.LayerNorm", "output.LayerNorm"):
            weights[prefix + norm + ".weight"] = np.ones(HIDDEN, np.float32)
            weights[prefix + norm + ".bias"] = np.zeros(HIDDEN, np.float32)
    return weights


def _config(root):
    cfg = {
        "model_type": "splinter",
        "architectures": ["SplinterForQuestionAnswering"],
        "hidden_size": 768,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "intermediate_size": 3072,
        "vocab_size": 28996,
        "max_position_embeddings": 512,
        "type_vocab_size": 2,
        "layer_norm_eps": 1e-12,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_position_profile_and_epsilon_preserve_checkpoint(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["max_sequence_length"] == 64
    assert cfg["type_vocab_size"] == 2
    assert cfg["layer_norm_eps"] == 1e-12
    assert resolve(tmp_path, 512)["max_sequence_length"] == 512


@pytest.mark.parametrize("maximum", [0, 513, True, 4.5])
def test_invalid_sequence_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"is_decoder": True},
        {"add_cross_attention": True},
        {"hidden_act": "gelu_new"},
        {"type_vocab_size": 0},
        {"layer_norm_eps": 0},
        {"num_attention_heads": 5},
    ],
)
def test_unsupported_topology_is_rejected(tmp_path, changes):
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
        {"task": "text_to_head_scores"},
        {"max_batch_size": 2},
        {"quantization": "fp8"},
        {"dynamic_kv_cache": True},
        {"image_height": 224},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "splinter", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp16_engine_matches_fp32(tmp_path):
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    (tmp_path / "config.json").write_text(json.dumps(_CONFIG))
    cfg = resolve(tmp_path, 16)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    ids = torch.tensor([[1, 5, 9, 2, 15, 0, 7, 3]], dtype=torch.int32, device="cuda")
    positions = torch.arange(ids.shape[1], dtype=torch.int32, device="cuda")[None]
    features = {}
    for precision in ("fp16", "fp32"):
        engine = runtime.deserialize_cuda_engine(build_engine(_weights(), cfg, precision=precision))
        assert engine.get_tensor_dtype("last_hidden_state") == trt.float32
        context = engine.create_execution_context()
        output = torch.empty((1, ids.shape[1], HIDDEN), device="cuda")
        for name, tensor in (
            ("input_ids", ids),
            ("position_ids", positions),
            ("last_hidden_state", output),
        ):
            if name != "last_hidden_state":
                context.set_input_shape(name, tuple(tensor.shape))
            context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        features[precision] = output.cpu()
    assert torch.isfinite(features["fp16"]).all()
    assert torch.allclose(features["fp16"], features["fp32"], atol=2e-2)
    with pytest.raises(ValueError, match="precision"):
        build_engine(_weights(), cfg, precision="bf16")
