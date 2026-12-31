# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from families.ovis2.model import build, build_engine, resolve
from tensorrt_model_connect import BuildRequest
from tools.variant_coverage import covers_variant


def _config(root):
    vision = dict(
        hidden_act="silu",
        hidden_stride=2,
        tokenize_function="softmax",
        hidden_size=1024,
        num_attention_heads=8,
        num_hidden_layers=24,
        intermediate_size=2816,
        patch_size=14,
        image_size=448,
        vocab_size=65536,
        num_visual_indicator_tokens=5,
        rms_norm_eps=1e-5,
    )
    model = dict(
        model_type="ovis2",
        architectures=["Ovis2ForConditionalGeneration"],
        vision_config=vision,
        hidden_size=896,
        text_config=dict(hidden_size=896),
    )
    processor = dict(
        size=dict(height=448, width=448),
        resample=3,
        crop_to_patches=True,
        min_patches=1,
        max_patches=12,
        image_mean=[0.48145466, 0.4578275, 0.40821073],
        image_std=[0.26862954, 0.26130258, 0.27577711],
    )
    (root / "config.json").write_text(json.dumps(model))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return model, processor


def test_complete_visual_tokenizer_contract(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["vocab_size"] - cfg["num_visual_indicator_tokens"] == 65531
    assert runtime["outputs"] == [dict(name="image_features", channels=896, stride=28)]


@pytest.mark.parametrize(
    "changes",
    [
        {"qkv_bias": True},
        {"mlp_bias": True},
        {"hidden_stride": 1},
        {"tokenize_function": "gumbel_argmax"},
        {"image_size": 447},
        {"num_attention_heads": 3},
        {"rms_norm_eps": 0},
        {"vocab_size": 5},
    ],
)
def test_incompatible_vision_topology_is_rejected(tmp_path, changes):
    model, _ = _config(tmp_path)
    model["vision_config"].update(changes)
    (tmp_path / "config.json").write_text(json.dumps(model))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"crop_to_patches": False},
        {"max_patches": 1},
        {"resample": 2},
        {"do_normalize": False},
        {"image_std": [1, 1, 1]},
    ],
)
def test_processor_semantics_are_preserved(tmp_path, changes):
    _, processor = _config(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(dict(processor, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "bf16"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"task": "image_generation"},
        {"quantization": "fp8"},
        {"max_sequence_length": 64},
    ],
)
def test_unsupported_build_requests_fail_before_loading(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "ovis2.bundle", "ovis2", "image_to_spatial_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def _tiny_weights(cfg):
    rng = np.random.default_rng(3)
    width, inner = cfg["hidden_size"], cfg["intermediate_size"]
    patch, grid = cfg["patch_size"], cfg["image_size"] // cfg["patch_size"]
    classes = cfg["vocab_size"] - cfg["num_visual_indicator_tokens"]

    def normal(*shape, scale=0.05):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    prefix = "vision_tower.transformer."
    weights = {
        prefix + "embeddings.patch_embedding.weight": normal(width, 3, patch, patch),
        prefix + "embeddings.patch_embedding.bias": normal(width),
        prefix + "embeddings.rms_norm.weight": 1 + normal(width),
        prefix + "embeddings.position_embedding.weight": normal(grid * grid, width),
        prefix + "rms_norm.weight": 1 + normal(width),
        "vision_tower.head_linear.weight": normal(classes, 4 * width),
        "vision_tower.head_norm.weight": 1 + normal(classes),
        "vision_tower.head_norm.bias": normal(classes),
        "visual_embeddings_table.weight": normal(cfg["vocab_size"], cfg["projection_dim"]),
    }
    for index in range(cfg["num_hidden_layers"]):
        layer = f"{prefix}encoder.layers.{index}."
        weights[layer + "rms_norm1.weight"] = 1 + normal(width)
        weights[layer + "rms_norm2.weight"] = 1 + normal(width)
        for name in ("q", "k", "v", "out"):
            weights[layer + f"attention.{name}_proj.weight"] = normal(width, width)
        weights[layer + "ffn.gate_proj.weight"] = normal(inner, width)
        weights[layer + "ffn.up_proj.weight"] = normal(inner, width)
        weights[layer + "ffn.down_proj.weight"] = normal(width, inner)
    return weights


def _run_plan(plan, pixels):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    assert engine.get_tensor_dtype("pixel_values") == trt.float32
    assert engine.get_tensor_dtype("image_features") == trt.float32
    context = engine.create_execution_context()
    source = torch.from_numpy(pixels).cuda()
    output = torch.empty(tuple(engine.get_tensor_shape("image_features")), device="cuda")
    context.set_tensor_address("pixel_values", source.data_ptr())
    context.set_tensor_address("image_features", output.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return output.cpu().numpy()


@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
def test_tiny_fp16_engine_follows_fp32_engine():
    cfg = dict(
        image_size=56,
        patch_size=14,
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        intermediate_size=128,
        rms_norm_eps=1e-5,
        hidden_stride=2,
        vocab_size=69,
        num_visual_indicator_tokens=5,
        projection_dim=32,
    )
    weights = _tiny_weights(cfg)
    pixels = np.random.default_rng(4).standard_normal((1, 3, 56, 56)).astype(np.float32)
    full = _run_plan(build_engine(weights, cfg, precision="fp32"), pixels)
    half = _run_plan(build_engine(weights, cfg, precision="fp16"), pixels)
    assert full.shape == half.shape == (1, 32, 2, 2)
    assert np.isfinite(half).all()
    rows, other = full.reshape(32, -1).T, half.reshape(32, -1).T
    cosine = (rows * other).sum(1) / (np.linalg.norm(rows, axis=1) * np.linalg.norm(other, axis=1))
    assert cosine.min() > 0.999
    assert np.abs(full - half).max() < 0.01 * np.abs(full).max()


def test_unknown_precision_is_rejected():
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build_engine({}, {}, precision="bf16")
