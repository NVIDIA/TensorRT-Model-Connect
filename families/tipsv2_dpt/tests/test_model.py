# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from families.tipsv2_dpt.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    vision = dict(
        model_type="tipsv2_vision_model",
        hidden_act="gelu",
        qkv_bias=True,
        apply_layernorm=True,
        num_channels=3,
        num_register_tokens=1,
        image_size=448,
        patch_size=14,
        hidden_size=768,
        num_attention_heads=12,
        num_hidden_layers=12,
        mlp_ratio=4,
        out_indices=[3, 6, 9, 12],
        layer_norm_eps=1e-6,
    )
    model = dict(model_type="tipsv2_dpt", architectures=["TIPSv2DPTModel"], backbone_config=vision)
    processor = dict(
        size=dict(height=448, width=448),
        resample=2,
        do_normalize=False,
        do_rescale=True,
        do_resize=True,
        do_convert_rgb=True,
    )
    (root / "config.json").write_text(json.dumps(model))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return model, processor


def test_register_token_and_dpt_feature_taps_are_preserved(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["num_register_tokens"] == 1
    assert [m["name"] for m in runtime["outputs"]] == ["stage3", "stage6", "stage9", "stage12"]
    assert runtime["image_mean"] == [0.0] * 3 and runtime["image_std"] == [1.0] * 3


@pytest.mark.parametrize(
    "changes",
    [
        {"num_register_tokens": 0},
        {"hidden_act": "silu"},
        {"qkv_bias": False},
        {"num_attention_heads": 5},
        {"out_indices": [0, 6, 9, 12]},
        {"layer_norm_eps": 0},
    ],
)
def test_incompatible_vision_topology_is_rejected(tmp_path, changes):
    model, _ = _config(tmp_path)
    model["backbone_config"].update(changes)
    (tmp_path / "config.json").write_text(json.dumps(model))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"do_normalize": True},
        {"do_rescale": False},
        {"resample": 3},
        {"size": dict(height=224, width=224)},
    ],
)
def test_raw_rgb_processor_semantics_are_preserved(tmp_path, changes):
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
        {"task": "monocular_depth"},
        {"quantization": "fp8"},
        {"max_sequence_length": 64},
    ],
)
def test_unsupported_build_requests_fail_before_loading(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "vision.bundle", "tipsv2_dpt", "image_to_spatial_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def _tiny_weights(cfg, seed=7):
    rng = np.random.default_rng(seed)
    width, grid = cfg["hidden_size"], cfg["image_size"] // cfg["patch_size"]
    hidden = width * cfg["mlp_ratio"]

    def normal(*shape, scale=0.05):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    weights = {
        "patch_embed.proj.weight": normal(width, 3, cfg["patch_size"], cfg["patch_size"]),
        "patch_embed.proj.bias": normal(width),
        "pos_embed": normal(1, grid * grid + 1, width, scale=0.5),
        "cls_token": normal(1, 1, width, scale=0.5),
        "register_tokens": normal(1, 1, width, scale=0.5),
        "norm.weight": 1 + normal(width),
        "norm.bias": normal(width),
    }
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"blocks.{index}."
        for name, shape in (
            ("norm1", None),
            ("norm2", None),
            ("attn.qkv", (3 * width, width)),
            ("attn.proj", (width, width)),
            ("mlp.fc1", (hidden, width)),
            ("mlp.fc2", (width, hidden)),
        ):
            if shape is None:
                weights[prefix + name + ".weight"] = 1 + normal(width)
                weights[prefix + name + ".bias"] = normal(width)
            else:
                weights[prefix + name + ".weight"] = normal(*shape, scale=0.5 / np.sqrt(shape[1]))
                weights[prefix + name + ".bias"] = normal(shape[0])
        weights[prefix + "ls1.gamma"] = 0.5 + normal(width)
        weights[prefix + "ls2.gamma"] = 0.5 + normal(width)
    return weights


def _run_engine(plan, pixels, names):
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    assert engine.get_tensor_dtype("pixel_values") == trt.float32
    source = torch.from_numpy(pixels).cuda()
    context.set_tensor_address("pixel_values", source.data_ptr())
    outputs = {}
    for name in names:
        assert engine.get_tensor_dtype(name) == trt.float32
        outputs[name] = torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
        context.set_tensor_address(name, outputs[name].data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return {name: value.cpu().numpy() for name, value in outputs.items()}


def test_fp16_engine_matches_fp32_engine_with_float32_io(tmp_path):
    from families.tipsv2_dpt.model import build_engine

    _config(tmp_path)
    model = json.loads((tmp_path / "config.json").read_text())
    model["backbone_config"].update(hidden_size=64, num_attention_heads=4, num_hidden_layers=4)
    model["backbone_config"]["out_indices"] = [1, 2, 3, 4]
    (tmp_path / "config.json").write_text(json.dumps(model))
    cfg, runtime = resolve(tmp_path)
    weights = _tiny_weights(cfg)
    names = [output["name"] for output in runtime["outputs"]]
    pixels = np.random.default_rng(3).random((1, 3, 448, 448), dtype=np.float32)
    reference = _run_engine(build_engine(weights, cfg, np.float32), pixels, names)
    half = _run_engine(build_engine(weights, cfg, np.float16), pixels, names)
    for name in names:
        assert half[name].shape == reference[name].shape == (1, 64, 32, 32)
        assert np.isfinite(half[name]).all()
        error = np.linalg.norm(half[name] - reference[name]) / np.linalg.norm(reference[name])
        assert error < 1e-2, (name, error)
    with pytest.raises(NotImplementedError):
        build_engine(weights, cfg, np.float64)
