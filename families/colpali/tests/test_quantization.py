# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization: projections, the stored table, calibration helpers, a tiny engine."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch
from tensorrt_model_connect import BuildRequest
from families.colpali import calibrate_fp8_scales as calibration
from families.colpali import quantization as q
from families.colpali.model import build

TEXT = SimpleNamespace(hidden_size=2048, num_hidden_layers=18, intermediate_size=16384)
VISION = SimpleNamespace(hidden_size=1152, num_hidden_layers=27, image_size=448)
CONFIG = SimpleNamespace(vlm_config=SimpleNamespace(text_config=TEXT, vision_config=VISION))


def test_fp8_linear_matches_fake_quantization():
    torch.manual_seed(3)
    linear = torch.nn.Linear(32, 16)
    layer = q.FP8Linear(linear, 0.01)
    assert layer.weight.shape == (32, 16)
    assert layer.weight_scale == pytest.approx(float(linear.weight.abs().max()) / 448)
    value = torch.randn(4, 32)
    expected = linear(value)
    assert torch.nn.functional.cosine_similarity(layer(value), expected).min() > 0.99


def test_committed_table_quantizes_the_language_model_only():
    table = q.load_activation_scales(CONFIG)
    names = q.projections(CONFIG)
    assert sorted(table) == sorted(names)
    assert all(table[n] is None for n in names if n.startswith(q.VISION_PREFIX))
    text = [n for n in names if n.startswith(q.TEXT_PREFIX)]
    quantized = [n for n in text if table[n] is not None]
    assert len(quantized) >= len(text) - 4 and all(table[n] > 0 for n in quantized)


def test_unknown_model_config_names_the_tool():
    other = SimpleNamespace(vlm_config=SimpleNamespace(text_config=SimpleNamespace(
        hidden_size=8, num_hidden_layers=1, intermediate_size=8), vision_config=VISION))
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        q.load_activation_scales(other)


def test_quantize_model_checks_the_table():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = CONFIG
            self.layers = torch.nn.ModuleDict()

    model = Model()
    names = q.projections(CONFIG)
    with pytest.raises(ValueError, match="does not match"):
        q.quantize_model(model, {names[0]: 0.1})
    with pytest.raises(ValueError, match="no projection"):
        q.quantize_model(model, {**dict.fromkeys(names), names[0]: 0.1})
    with pytest.raises(ValueError, match="finite and positive"):
        q.quantize_model(model, {**dict.fromkeys(names), names[0]: 0.0})
    with pytest.raises(RuntimeError, match="no projection"):
        q.quantize_model(model, dict.fromkeys(names))


@pytest.mark.parametrize("change", [{"precision": "fp32"}, {"quantization": "int8"}])
def test_fp8_profile_is_checked(tmp_path, change):
    request = BuildRequest(model_dir=tmp_path, output_path=tmp_path / "model.bundle",
        family="colpali", task="text_image_to_relevance", precision="fp16", quantization="fp8")
    with pytest.raises(NotImplementedError):
        build(replace(request, **change), None)


def test_calibration_table_marks_outliers_and_recipe():
    names = q.projections(CONFIG)
    amax = dict.fromkeys(names, 448.0)
    outlier = f"{q.TEXT_PREFIX}.7.mlp.down_proj"
    amax[outlier] = 448.0 * 100
    table = calibration.scale_table(amax, names, lambda n: n.startswith(q.TEXT_PREFIX))
    assert table[outlier] is None and table[f"{q.TEXT_PREFIX}.0.mlp.down_proj"] == 1.0
    assert table[f"{q.VISION_PREFIX}.0.mlp.fc1"] is None
    with pytest.raises(RuntimeError, match="no input"):
        calibration.scale_table({}, names, lambda n: True)
    with pytest.raises(SystemExit):
        calibration.main(["calibrate"])


def test_tiny_fp8_engine(tmp_path):
    import tensorrt as trt
    from families.colpali.graph import export_plan

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = torch.nn.Linear(64, 128)
            self.down = torch.nn.Linear(128, 64)

        def forward(self, pixel_values):
            value = pixel_values.half()
            return self.down(torch.nn.functional.gelu(self.up(value))).float()

    torch.manual_seed(5)
    block = Block().half().eval()
    value = torch.randn(1, 16, 64)
    expected = block(value)
    block.up = q.FP8Linear(block.up, float(value.abs().max()) / 448)
    hidden = torch.nn.functional.gelu(block.up(value.half()))
    block.down = q.FP8Linear(block.down, float(hidden.abs().max()) / 448)
    plan = export_plan(block, (value,), ("pixel_values",), "image_features", tmp_path,
        detailed=True)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "fp8" in info.lower()
    context = engine.create_execution_context()
    source, result = value.cuda(), torch.empty(1, 16, 64, device="cuda")
    context.set_tensor_address("pixel_values", source.data_ptr())
    context.set_tensor_address("image_features", result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    actual = result.cpu()
    assert torch.isfinite(actual).all()
    assert torch.nn.functional.cosine_similarity(actual[0], expected[0]).min() > 0.98
