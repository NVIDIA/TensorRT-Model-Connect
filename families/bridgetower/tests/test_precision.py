# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""fp16 BridgeTower engines: they build, stay finite and track the fp32 engines (GPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from families.bridgetower.config import resolve_config
from families.bridgetower.weights import (
    LoadedWeights,
    expected_backbone_shapes,
    expected_itc_head_shapes,
    expected_itm_head_shapes,
)

from .test_model import _write_tiny_dir


def tiny_model(tmp_path: Path, seed: int = 0):
    """Tiny config (4 heads of 16) and random weights for every backbone and head tensor."""

    def four_heads(config: dict) -> None:
        config["num_attention_heads"] = 4
        config["text_config"]["num_attention_heads"] = 4

    model_dir = _write_tiny_dir(tmp_path, config_override=four_heads)
    cfg = resolve_config(model_dir)
    rng = np.random.default_rng(seed)
    shapes = {
        **expected_backbone_shapes(cfg),
        **expected_itc_head_shapes(cfg),
        **expected_itm_head_shapes(cfg),
    }
    tensors = {}
    for name, shape in shapes.items():
        if "LayerNorm.weight" in name or "ln_" in name and name.endswith(".weight"):
            tensors[name] = (1.0 + rng.normal(0, 0.05, shape)).astype(np.float32)
        else:
            tensors[name] = rng.normal(0, 0.1, shape).astype(np.float32)
    return model_dir, cfg, LoadedWeights(tensors=tensors, has_itc_heads=True, has_itm_head=True)


def run_engines(cfg, weights, precision: str, quant=None, seq: int = 7, seed: int = 1) -> dict:
    """Build the three engines, run image -> text -> cross-modal once, return all outputs."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    from families.bridgetower.graph import (
        build_cross_modal_network,
        build_text_network,
        build_vision_network,
        serialize_engine,
    )

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    max_seq = cfg.text.max_model_sequence_length
    k_layers, d, n_img = cfg.num_hidden_layers, cfg.hidden_size, cfg.vision.num_positions
    plans = {}
    for name, build_fn, shapes in (
        ("vision", build_vision_network, None),
        (
            "text",
            build_text_network,
            {
                key: ((1, 1), (1, seq), (1, max_seq))
                for key in ("input_ids", "position_ids", "attention_mask")
            },
        ),
        (
            "cross",
            build_cross_modal_network,
            {
                "image_bridge": ((1, k_layers, n_img, d),) * 3,
                "text_bridge": (
                    (1, k_layers, 1, d),
                    (1, k_layers, seq, d),
                    (1, k_layers, max_seq, d),
                ),
                "attention_mask": ((1, 1), (1, seq), (1, max_seq)),
            },
        ),
    ):
        keepalive: list = []
        network = builder.create_network(flags)
        extra = {} if quant is None else {"quant": quant}
        build_fn(network, cfg, weights, precision, keepalive, **extra)
        plans[name] = serialize_engine(builder, network, profile_shapes=shapes, **extra)
    runtime = trt.Runtime(logger)

    def execute(plan, feeds):
        engine = runtime.deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        buffers = {}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                buffers[name] = feeds[name].contiguous().cuda()
                context.set_input_shape(name, tuple(buffers[name].shape))
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if name not in buffers:
                buffers[name] = torch.empty(tuple(context.get_tensor_shape(name)), device="cuda")
            context.set_tensor_address(name, buffers[name].data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {name: value.cpu() for name, value in buffers.items() if name not in feeds}

    rng = np.random.default_rng(seed)
    size = cfg.vision.image_size
    pixels = torch.from_numpy(rng.normal(0, 1, (1, 3, size, size)).astype(np.float32))
    ids = torch.from_numpy(rng.integers(4, cfg.text.vocab_size, (1, seq)).astype(np.int32))
    positions = torch.arange(seq, dtype=torch.int32)[None] + cfg.text.pad_token_id + 1
    mask = torch.ones((1, seq), dtype=torch.int32)
    mask[0, -2:] = 0  # two padded keys exercise the attention mask
    vision = execute(plans["vision"], {"pixel_values": pixels})
    text = execute(
        plans["text"], {"input_ids": ids, "position_ids": positions, "attention_mask": mask}
    )
    cross = execute(
        plans["cross"],
        {
            "image_bridge": vision["image_bridge"],
            "text_bridge": text["text_bridge"],
            "attention_mask": mask,
        },
    )
    return {**vision, **text, **cross}


def cosine(left, right) -> float:
    import torch

    return torch.nn.functional.cosine_similarity(
        left.reshape(-1).double(), right.reshape(-1).double(), dim=0
    ).item()


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_engines_track_fp32(tmp_path: Path) -> None:
    """All three fp16 engines build, are finite and give the fp32 engines' outputs closely."""
    import torch

    _, cfg, weights = tiny_model(tmp_path)
    reference = run_engines(cfg, weights, "fp32")
    half = run_engines(cfg, weights, "fp16")
    assert set(half) == set(reference)
    for name, value in half.items():
        assert torch.isfinite(value).all(), name
        assert value.dtype == torch.float32, name
        assert cosine(value, reference[name]) > 0.999, name
    assert torch.allclose(half["itm_logits"], reference["itm_logits"], atol=0.05)
