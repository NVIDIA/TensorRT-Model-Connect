# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.blenderbot.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = {
        "model_type": "blenderbot",
        "architectures": ["BlenderbotForConditionalGeneration"],
        "activation_function": "gelu",
        "d_model": 1280,
        "encoder_attention_heads": 32,
        "encoder_layers": 2,
        "encoder_ffn_dim": 5120,
        "max_position_embeddings": 128,
        "scale_embedding": True,
        "vocab_size": 8008,
        "normalize_before": True,
        "normalize_embedding": False,
        "static_position_embeddings": False,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_encoder_scale_and_native_position_profile_are_preserved(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["hidden_size"] == 1280
    assert cfg["num_hidden_layers"] == 2
    assert cfg["num_attention_heads"] == 32
    assert cfg["scale_embedding"] is True
    assert cfg["layer_norm_eps"] == 1e-5
    assert cfg["max_sequence_length"] == 64
    assert resolve(tmp_path, 128)["max_sequence_length"] == 128


@pytest.mark.parametrize("maximum", [0, 129, True, 4.5])
def test_invalid_sequence_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"activation_function": "gelu_new"},
        {"normalize_before": False},
        {"normalize_embedding": True},
        {"static_position_embeddings": True},
        {"extra_pos_embeddings": 2},
        {"encoder_attention_heads": 3},
        {"encoder_layers": 0},
    ],
)
def test_incompatible_encoder_semantics_are_rejected(tmp_path, changes):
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
        tmp_path, tmp_path / "model.bundle", "blenderbot", "text_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def run_tiny_encoder(precision, quant_ctx=None, scales_from_reference=False):
    """Build a small random encoder and return (engine features, Transformers FP32 features)."""
    import tensorrt as trt
    import torch
    from transformers import BlenderbotConfig, BlenderbotModel

    from families.blenderbot.model import build_engine

    torch.manual_seed(2029)
    config = BlenderbotConfig(
        vocab_size=96,
        d_model=64,
        encoder_layers=2,
        decoder_layers=1,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        max_position_embeddings=32,
        scale_embedding=True,
    )
    reference = BlenderbotModel(config).eval().get_encoder()
    ids = torch.tensor([[5, 17, 0, 95, 33, 2, 61, 7, 12, 2]])
    amax, hooks = {}, []
    if scales_from_reference:
        for name, module in reference.named_modules():
            if isinstance(module, torch.nn.Linear):
                hooks.append(
                    module.register_forward_hook(
                        lambda mod, inp, out, name="model.encoder." + name: amax.__setitem__(
                            name, float(inp[0].abs().max())
                        )
                    )
                )
    with torch.inference_mode():
        expected = reference(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state[
            0
        ]
    for hook in hooks:
        hook.remove()
    weights = {
        "model.encoder." + name: value.numpy() for name, value in reference.state_dict().items()
    }
    cfg = dict(
        config.to_dict(),
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        layer_norm_eps=1e-5,
        max_sequence_length=16,
    )
    if scales_from_reference:
        quant_ctx = quant_ctx(amax)
    plan = build_engine(weights, cfg, precision=precision, quant_ctx=quant_ctx)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    tensors = {
        "input_ids": ids.to(torch.int32).cuda(),
        "position_ids": torch.arange(ids.shape[1], dtype=torch.int32)[None].cuda(),
        "last_hidden_state": torch.empty(1, ids.shape[1], 64, device="cuda"),
    }
    for name in ("input_ids", "position_ids"):
        context.set_input_shape(name, tuple(tensors[name].shape))
    for name, tensor in tensors.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return tensors["last_hidden_state"][0].cpu(), expected


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_tiny_encoder_matches_reference(precision):
    import torch

    features, expected = run_tiny_encoder(precision)
    if precision == "fp32":
        torch.testing.assert_close(features, expected, atol=1e-4, rtol=1e-4)
    else:
        error = float((features - expected).abs().max()) / float(expected.abs().max())
        assert error < 1e-2, error
