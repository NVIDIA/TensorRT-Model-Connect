# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check indexed weight loading and TensorRT execution for LongCat2 experts."""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from families._bringup.longcat_flash.nvfp4_expert import (
    PROJECTIONS,
    ExpertCheckpoint,
    build_expert,
    load_first_expert,
)


@pytest.fixture
def split_checkpoint(tmp_path):
    config = {
        "model_type": "longcat_flash",
        "architectures": ["LongcatFlashForCausalLM"],
        "quantization_config": {
            "quant_method": "modelopt",
            "config_groups": {"group_0": {"weights": {"num_bits": 4, "group_size": 16}}},
        },
        "hidden_size": 16,
        "expert_ffn_hidden_size": 32,
        "num_hidden_layers": 2,
        "n_routed_experts": 3,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    locations = {}
    for name, (rows, columns) in zip(PROJECTIONS, [(32, 16), (32, 16), (16, 32)], strict=True):
        stem = f"model.layers.1.mlp.experts.2.{name}"
        tensors = {
            f"{stem}.weight": torch.full((rows, columns // 2), 0x21, dtype=torch.uint8),
            f"{stem}.weight_scale": torch.ones((rows, columns // 16)).to(torch.float8_e4m3fn),
            f"{stem}.weight_scale_2": torch.tensor([0.5]),
            f"{stem}.input_scale": torch.tensor([0.25]),
        }
        filename = f"{name}.safetensors"
        save_file(tensors, tmp_path / filename)
        locations.update(dict.fromkeys(tensors, filename))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": locations}))
    return tmp_path


def test_load_expert_from_indexed_shards(split_checkpoint):
    expert = ExpertCheckpoint(split_checkpoint).load_expert(layer=1, expert=2)
    assert {name: value.shape for name, value in expert.items()} == {
        "gate_proj": (32, 16),
        "up_proj": (32, 16),
        "down_proj": (16, 32),
    }
    for projection in expert.values():
        assert (projection.packed == 0x21).all()
        assert projection.input_scale == 0.25
        assert projection.global_scale.tolist() == [0.5]


def test_reject_out_of_range_experts_and_unsafe_index_entries(split_checkpoint):
    checkpoint = ExpertCheckpoint(split_checkpoint)
    with pytest.raises(ValueError, match="layer index"):
        checkpoint.load_expert(layer=2, expert=0)
    with pytest.raises(ValueError, match="routed expert index"):
        checkpoint.load_expert(layer=1, expert=3)
    with pytest.raises(ValueError, match="no valid shard"):
        checkpoint.load_expert(layer=1, expert=0)
    index = split_checkpoint / "model.safetensors.index.json"
    data = json.loads(index.read_text())
    data["weight_map"]["model.layers.1.mlp.experts.2.gate_proj.weight"] = "../gate_proj.safetensors"
    index.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="no valid shard"):
        ExpertCheckpoint(split_checkpoint).load_expert(layer=1, expert=2)


def _reference_weight(projection):
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    packed = torch.from_numpy(projection.packed)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(projection.shape).long()
    values = torch.where(codes & 8 != 0, -1, 1) * magnitudes[codes & 7]
    scales = torch.from_numpy(projection.block_scales).view(torch.float8_e4m3fn).float()
    return (values * scales.repeat_interleave(16, dim=-1)) * float(projection.global_scale[0])


def _reference_activation(value, global_scale):
    blocks = value.reshape(value.shape[0], -1, 16)
    amax = blocks.abs().amax(dim=-1, keepdim=True) / (6 * global_scale)
    scale = amax.clamp(max=448).to(torch.float8_e4m3fn).float() * global_scale
    absolute = (blocks.abs() / torch.where(scale == 0, 1.0, scale)).clamp(max=6)
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    codes = torch.bucketize(absolute, midpoints)
    is_tie = absolute == midpoints[codes.clamp(max=len(midpoints) - 1)]
    codes += (is_tie & (codes % 2 != 0)).long()
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])[codes]
    return (torch.copysign(values, blocks) * scale).reshape_as(value)


@pytest.fixture(scope="module")
def published_checkpoint():
    value = os.environ.get("TRTMC_LONGCAT2_EXPERT_SNAPSHOT")
    if not value:
        pytest.skip("requires the pinned LongCat2 index and first weight shard")
    return ExpertCheckpoint(Path(value))


def test_published_index_agrees_with_standalone_shard(published_checkpoint):
    root = published_checkpoint.directory
    standalone = load_first_expert(root, root / "model-00001-of-00173.safetensors")
    indexed = published_checkpoint.load_expert(layer=0, expert=0)
    for name in PROJECTIONS:
        assert (indexed[name].packed == standalone[name].packed).all()
        assert (indexed[name].block_scales == standalone[name].block_scales).all()
        assert indexed[name].global_scale.tolist() == standalone[name].global_scale.tolist()
        assert indexed[name].input_scale == standalone[name].input_scale


@pytest.mark.parametrize("expert_id,quantized", [(0, True), (3, False)])
def test_published_expert_tensor_rt(published_checkpoint, expert_id, quantized):
    import tensorrt as trt
    from torch.nn import functional

    assert torch.cuda.is_available(), "selected LongCat2 expert test requires CUDA"
    projections = published_checkpoint.load_expert(layer=0, expert=expert_id)
    hidden_size = projections["gate_proj"].shape[1]
    generator = torch.Generator().manual_seed(593)
    hidden = torch.randn(4, hidden_size, generator=generator) * 0.25
    hidden[0].zero_()
    expected = {}

    def project(value, name):
        projection = projections[name]
        if quantized:
            value = _reference_activation(value, projection.input_scale)
            expected["activation_" + name] = value
        expected[name] = functional.linear(value, _reference_weight(projection))
        return expected[name]

    gate = project(hidden, "gate_proj")
    up = project(hidden, "up_proj")
    project(functional.silu(gate) * up, "down_proj")

    logger = trt.Logger(trt.Logger.WARNING)
    plan = build_expert(projections, hidden.shape[0], logger, quantize_activations=quantized)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    inputs = hidden.cuda().contiguous()
    assert context.set_tensor_address("hidden", inputs.data_ptr())
    outputs = {}
    for name, reference in expected.items():
        assert tuple(engine.get_tensor_shape(name)) == tuple(reference.shape)
        outputs[name] = torch.empty_like(reference, device="cuda")
        assert context.set_tensor_address(name, outputs[name].data_ptr())
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    for name, output in outputs.items():
        torch.testing.assert_close(output.cpu(), expected[name], atol=2e-4, rtol=2e-4, msg=name)
