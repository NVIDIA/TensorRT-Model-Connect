# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization: projections, the stored table, calibration helpers, a tiny engine."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tensorrt_model_connect import BuildRequest

from families.evolla import calibrate_fp8_scales as calibration
from families.evolla import quantization as q
from families.evolla.model import build
from tools.variant_coverage import covers_variant

CONFIG = SimpleNamespace(hidden_size=4096, num_hidden_layers=32, intermediate_size=14336)


def committed():
    path = Path(q.__file__).parent / q.ACTIVATION_SCALES_FILENAME
    return json.loads(path.read_text(encoding="utf-8"))


class _Model(torch.nn.Module):
    """The attribute layout ``quantize_model`` walks: ``model.layers.N.<projection>``."""

    def __init__(self, config, norm):
        super().__init__()
        self.config = config
        self.model = torch.nn.Module()
        self.model.norm = torch.nn.Module()
        self.model.norm.weight = torch.nn.Parameter(norm, requires_grad=False)
        self.model.layers = torch.nn.ModuleList()
        for _ in range(config.num_hidden_layers):
            layer = torch.nn.Module()
            layer.self_attn = torch.nn.Module()
            layer.mlp = torch.nn.Module()
            for stem in q.PROJECTIONS:
                parent, _, child = stem.partition(".")
                setattr(getattr(layer, parent), child, torch.nn.Linear(16, 16, bias=False))
            self.model.layers.append(layer)


def test_fp8_linear_matches_the_linear():
    torch.manual_seed(3)
    linear = torch.nn.Linear(32, 16, bias=False)
    layer = q.FP8Linear(linear, 0.01)
    assert layer.weight.shape == (32, 16)
    assert (layer.in_features, layer.out_features) == (32, 16)
    assert layer.weight_scale == pytest.approx(float(linear.weight.abs().max()) / 448)
    value = torch.randn(4, 32)
    assert torch.nn.functional.cosine_similarity(layer(value), linear(value)).min() > 0.99


def test_committed_table_covers_every_language_projection():
    table = committed()
    assert list(table) == [q.scale_key(CONFIG)] == ["evolla-h4096-l32-i14336"]
    scales = table[q.scale_key(CONFIG)]["scales"]
    names = q.projections(CONFIG)
    assert len(names) == 32 * 7 and sorted(scales) == sorted(names)
    quantized = [n for n in names if scales[n] is not None]
    assert len(quantized) >= len(names) - 4 and all(scales[n] > 0 for n in quantized)


def test_quantize_model_replaces_the_calibrated_projections():
    entry = committed()[q.scale_key(CONFIG)]
    model = _Model(CONFIG, torch.tensor(entry["final_norm_head"] + [1.0] * 8))
    count = q.quantize_model(model)
    assert count == sum(v is not None for v in entry["scales"].values())
    layer = model.model.layers[5]
    assert isinstance(layer.mlp.down_proj, q.FP8Linear)
    assert isinstance(layer.self_attn.q_proj, q.FP8Linear)


def test_other_checkpoint_or_config_names_the_tool():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        q.load_activation_scales(_Model(CONFIG, torch.ones(16)))
    other = SimpleNamespace(hidden_size=16, num_hidden_layers=1, intermediate_size=16)
    with pytest.raises(NotImplementedError, match="evolla-h16-l1-i16"):
        q.load_activation_scales(_Model(other, torch.ones(16)))


def test_quantize_model_checks_the_table():
    config = SimpleNamespace(hidden_size=16, num_hidden_layers=2, intermediate_size=16)
    model = _Model(config, torch.ones(16))
    names = q.projections(config)
    with pytest.raises(ValueError, match="does not match"):
        q.quantize_model(model, {names[0]: 0.1})
    with pytest.raises(ValueError, match="finite and positive"):
        q.quantize_model(model, {**dict.fromkeys(names), names[0]: 0.0})
    with pytest.raises(RuntimeError, match="no projection"):
        q.quantize_model(model, dict.fromkeys(names))
    del model.model.layers[1].mlp.up_proj
    with pytest.raises(ValueError, match="no projection model.layers.1.mlp.up_proj"):
        q.quantize_model(model, dict.fromkeys(names, 0.1))


@pytest.mark.parametrize(
    "change", [{"precision": "fp32"}, {"quantization": "int8"}, {"quantization": "nvfp4"}]
)
def test_fp8_profile_is_checked(tmp_path, change):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="evolla",
        task="protein_text_to_text",
        precision="fp16",
        quantization="fp8",
    )
    with pytest.raises(NotImplementedError):
        build(replace(request, **change), None)


def test_calibration_names_and_outliers():
    name = "model.layers.7.mlp.down_proj"
    assert calibration.projection_name(name) == name
    assert calibration.projection_name("model.layers.7.adapter.cross_attention.query") is None
    assert calibration.projection_name("model.protein_encoder.layers.0.mlp.down_proj") is None
    assert calibration.projection_name(name + ".lora") is None
    names = q.projections(CONFIG)
    scales = dict.fromkeys(names, 1.0)
    scales["model.layers.4.mlp.down_proj"] = 25.0
    kept = calibration.drop_outliers(scales)
    assert kept["model.layers.4.mlp.down_proj"] is None
    assert kept["model.layers.3.mlp.down_proj"] == 1.0
    with pytest.raises(SystemExit):
        calibration.main([])


@pytest.mark.trt
@covers_variant(precision="fp16", quantization="fp8")
def test_tiny_fp8_engine(tmp_path):
    import tensorrt as trt

    from families.evolla.graph import export_plan

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = torch.nn.Linear(64, 128, bias=False)
            self.down = torch.nn.Linear(128, 64, bias=False)

        def forward(self, input_ids, protein_features):
            value = protein_features.half() + input_ids[..., None].half() * 0
            return self.down(torch.nn.functional.silu(self.up(value))).float()

    torch.manual_seed(5)
    block = Block().half().eval()
    value = torch.randn(1, 16, 64)
    ids = torch.ones(1, 16, dtype=torch.int32)
    expected = block(ids, value)
    block.up = q.FP8Linear(block.up, float(value.abs().max()) / 448)
    hidden = torch.nn.functional.silu(block.up(value.half()))
    block.down = q.FP8Linear(block.down, float(hidden.abs().max()) / 448)
    plan = export_plan(
        block, (ids, value), ("input_ids", "protein_features"), "logits", tmp_path, detailed=True
    )
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "fp8" in info.lower()
    context = engine.create_execution_context()
    source, result = value.cuda(), torch.empty(1, 16, 64, device="cuda")
    tokens = ids.cuda()
    context.set_tensor_address("input_ids", tokens.data_ptr())
    context.set_tensor_address("protein_features", source.data_ptr())
    context.set_tensor_address("logits", result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    actual = result.cpu()
    assert torch.isfinite(actual).all()
    assert torch.nn.functional.cosine_similarity(actual[0], expected[0]).min() > 0.98
