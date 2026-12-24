# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP16 and FP32 builds: accepted precisions and tiny engines with float32 inputs and outputs."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def _request(**changes):
    values = dict(
        dynamic_kv_cache=False,
        task="images_text_to_text",
        backend="trt",
        precision="fp16",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        quantization=None,
        fp32_layers=(),
        video_num_frames=None,
        mtp_seq_len=None,
        max_prefill_tokens=None,
        model_dir="/nonexistent",
    )
    values.update(changes)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("precision", ["bf16", "int8", "fp8"])
def test_other_precisions_are_refused_before_reading_the_checkpoint(precision):
    pytest.importorskip("tensorrt")
    from families.paddleocr_vl.model import build

    with pytest.raises(NotImplementedError, match="fp16 or fp32"):
        build(_request(precision=precision), writer=None)


@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_accepted_precisions_reach_the_checkpoint(precision):
    pytest.importorskip("tensorrt")
    from families.paddleocr_vl.model import build

    with pytest.raises(FileNotFoundError):
        build(_request(precision=precision), writer=None)


def _gpu():
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("Tiny PaddleOCR engines need a CUDA GPU")
    return torch


def _run(plan, inputs):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    outputs = {}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            assert engine.get_tensor_dtype(name) in (trt.float32, trt.int32), name
            tensor = torch.as_tensor(inputs[name]).cuda().contiguous()
            inputs[name] = tensor
        else:
            assert engine.get_tensor_dtype(name) == trt.float32, name
            tensor = torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
            outputs[name] = tensor
        context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return {name: value.cpu().numpy() for name, value in outputs.items()}


TEXT = dict(
    hidden_size=64,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    intermediate_size=96,
    num_hidden_layers=2,
    vocab_size=48,
    rms_norm_eps=1e-6,
    rope_theta=10000.0,
    mrope_section=[2, 3, 3],
)


def _decoder_weights(rng):
    width, inner = TEXT["hidden_size"], TEXT["intermediate_size"]
    q, kv = TEXT["num_attention_heads"] * 16, TEXT["num_key_value_heads"] * 16
    weights = {
        "model.embed_tokens.weight": rng.standard_normal((48, width)),
        "model.norm.weight": 1 + 0.1 * rng.standard_normal(width),
        "lm_head.weight": rng.standard_normal((48, width)) / 8,
    }
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        for name, shape in (
            ("self_attn.q_proj", (q, width)),
            ("self_attn.k_proj", (kv, width)),
            ("self_attn.v_proj", (kv, width)),
            ("self_attn.o_proj", (width, q)),
            ("mlp.gate_proj", (inner, width)),
            ("mlp.up_proj", (inner, width)),
            ("mlp.down_proj", (width, inner)),
        ):
            weights[f"{prefix}.{name}.weight"] = rng.standard_normal(shape) / np.sqrt(shape[1])
        for name in ("input_layernorm", "post_attention_layernorm"):
            weights[f"{prefix}.{name}.weight"] = 1 + 0.1 * rng.standard_normal(width)
    return {key: value.astype(np.float32) for key, value in weights.items()}


def test_tiny_fp16_decoder_matches_fp32_with_float32_io():
    _gpu()
    from families.paddleocr_vl.decoder_builder import build_decoder

    rng = np.random.default_rng(0)
    weights, length = _decoder_weights(rng), 16
    inputs = dict(
        input_ids=np.r_[rng.integers(0, 48, 10), np.zeros(6, np.int64)].astype(np.int32),
        attention_mask=np.r_[np.ones(10), np.zeros(6)].astype(np.int32),
        image_rows=np.zeros((length, 64), np.float32),
        image_mask=np.zeros((length, 1), np.float32),
        position_ids=np.tile(np.arange(length, dtype=np.int32), (3, 1)),
        last_index=np.array([9], np.int32),
    )
    inputs["image_rows"][2:5] = rng.standard_normal((3, 64))
    inputs["image_mask"][2:5] = 1
    plans = {p: build_decoder(weights, TEXT, length, precision=p) for p in ("fp32", "fp16")}
    logits = {p: _run(plan, dict(inputs))["logits"] for p, plan in plans.items()}
    assert np.isfinite(logits["fp16"]).all()
    error = np.linalg.norm(logits["fp16"] - logits["fp32"]) / np.linalg.norm(logits["fp32"])
    assert error < 0.03, error


def test_tiny_fp16_vision_matches_fp32_with_float32_io():
    _gpu()
    from families.paddleocr_vl.vision_builder import build_vision

    rng = np.random.default_rng(1)
    width, inner, text = 32, 64, 48
    cfg = SimpleNamespace(
        hidden_size=width,
        num_attention_heads=2,
        patch_size=14,
        image_size=56,
        num_hidden_layers=1,
        layer_norm_eps=1e-6,
    )
    prefix = "visual.vision_model"
    weights = {
        f"{prefix}.embeddings.patch_embedding.weight": rng.standard_normal((width, 3, 14, 14)) / 24,
        f"{prefix}.embeddings.patch_embedding.bias": rng.standard_normal(width) / 8,
        f"{prefix}.embeddings.position_embedding.weight": rng.standard_normal((16, width)) / 4,
        "mlp_AR.linear_1.weight": rng.standard_normal((width * 4, width * 4)) / 12,
        "mlp_AR.linear_1.bias": np.zeros(width * 4),
        "mlp_AR.linear_2.weight": rng.standard_normal((text, width * 4)) / 12,
        "mlp_AR.linear_2.bias": np.zeros(text),
    }
    for name in (f"{prefix}.post_layernorm", "mlp_AR.pre_norm"):
        weights[name + ".weight"], weights[name + ".bias"] = np.ones(width), np.zeros(width)
    layer = f"{prefix}.encoder.layers.0"
    for name, shape in (
        ("self_attn.q_proj", (width, width)),
        ("self_attn.k_proj", (width, width)),
        ("self_attn.v_proj", (width, width)),
        ("self_attn.out_proj", (width, width)),
        ("mlp.fc1", (inner, width)),
        ("mlp.fc2", (width, inner)),
    ):
        weights[f"{layer}.{name}.weight"] = rng.standard_normal(shape) / np.sqrt(shape[1])
        weights[f"{layer}.{name}.bias"] = rng.standard_normal(shape[0]) / 8
    for name in ("layer_norm1", "layer_norm2"):
        weights[f"{layer}.{name}.weight"], weights[f"{layer}.{name}.bias"] = (
            np.ones(width),
            np.zeros(width),
        )
    weights = {key: np.asarray(value, np.float32) for key, value in weights.items()}
    pixels = rng.uniform(-1, 1, (1, 3, 56, 56)).astype(np.float32)
    features = {
        p: _run(build_vision(weights, cfg, 56, 56, precision=p), dict(pixel_values=pixels))[
            "image_features"
        ]
        for p in ("fp32", "fp16")
    }
    assert features["fp16"].shape == (4, text) and np.isfinite(features["fp16"]).all()
    error = np.linalg.norm(features["fp16"] - features["fp32"]) / np.linalg.norm(features["fp32"])
    assert error < 0.03, error
