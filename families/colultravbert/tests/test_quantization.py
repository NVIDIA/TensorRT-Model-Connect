# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization: projections, the stored table, calibration helpers, a tiny engine."""

from dataclasses import replace

import pytest
import torch
from tensorrt_model_connect import BuildRequest
from families.colultravbert import calibrate_fp8_scales as calibration
from families.colultravbert import quantization as q
from families.colultravbert.model import build
from tools.variant_coverage import covers_variant

CONFIG = {
    "text_config": {"hidden_size": 768, "num_hidden_layers": 24, "intermediate_size": 1024},
    "vision_config": {
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "intermediate_size": 3072,
        "image_size": 512,
    },
}
TEXT = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
TEXT += ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
VISION = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj")
VISION += ("mlp.fc1", "mlp.fc2")


def _names(text_layers=24, vision_layers=12):
    names = [f"text_model.layers.{i}.{stem}" for i in range(text_layers) for stem in TEXT]
    names += [
        f"vision_model.encoder.layers.{i}.{stem}" for i in range(vision_layers) for stem in VISION
    ]
    return names


class _Model(torch.nn.Module):
    """Module tree with the checkpoint's projection names and a few others."""

    def __init__(self, text_layers=1, vision_layers=1):
        super().__init__()
        self.tree = {}
        for name in _names(text_layers, vision_layers) + ["connector.modality_projection"]:
            parent = self
            *path, leaf = name.split(".")
            for part in path:
                if not hasattr(parent, part):
                    parent.add_module(part, torch.nn.Module())
                parent = getattr(parent, part)
            parent.add_module(leaf, torch.nn.Linear(16, 16))


def test_fp8_linear_matches_fake_quantization():
    torch.manual_seed(3)
    linear = torch.nn.Linear(32, 16)
    layer = q.FP8Linear(linear, 0.01)
    assert layer.weight.shape == (32, 16)
    assert layer.weight_scale == pytest.approx(float(linear.weight.abs().max()) / 448)
    value = torch.randn(4, 32)
    expected = linear(value)
    assert torch.nn.functional.cosine_similarity(layer(value), expected).min() > 0.99


def test_projections_follow_the_recipe_names():
    model = _Model(text_layers=2, vision_layers=1)
    assert q.projections(model) == _names(2, 1)


def test_committed_table_quantizes_the_language_model_only():
    table = q.load_activation_scales(CONFIG)
    names = _names()
    assert sorted(table) == sorted(names)
    assert all(table[n] is None for n in names if n.startswith("vision_model."))
    text = [n for n in names if n.startswith("text_model.")]
    quantized = [n for n in text if table[n] is not None]
    assert len(quantized) >= len(text) - 4 and all(table[n] > 0 for n in quantized)


def test_unknown_model_config_names_the_tool():
    other = {**CONFIG, "text_config": {**CONFIG["text_config"], "num_hidden_layers": 2}}
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        q.load_activation_scales(other)


def test_quantize_model_checks_the_table():
    model = _Model()
    names = q.projections(model)
    with pytest.raises(ValueError, match="does not match"):
        q.quantize_model(model, CONFIG, {names[0]: 0.1})
    with pytest.raises(ValueError, match="finite and positive"):
        q.quantize_model(model, CONFIG, {**dict.fromkeys(names), names[0]: 0.0})
    with pytest.raises(RuntimeError, match="no projection"):
        q.quantize_model(model, CONFIG, dict.fromkeys(names))
    assert q.quantize_model(model, CONFIG, {**dict.fromkeys(names), names[0]: 0.1}) == 1
    assert isinstance(model.get_submodule(names[0]), q.FP8Linear)


@pytest.mark.parametrize("change", [{"precision": "fp32"}, {"quantization": "int8"}])
def test_fp8_profile_is_checked(tmp_path, change):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="colultravbert",
        task="text_image_to_relevance",
        precision="fp16",
        quantization="fp8",
    )
    with pytest.raises(NotImplementedError):
        build(replace(request, **change), None)


def test_calibration_table_marks_outliers_and_recipe():
    names = _names()
    amax = dict.fromkeys(names, 448.0)
    outlier = "text_model.layers.7.mlp.down_proj"
    amax[outlier] = 448.0 * 100
    table = calibration.scale_table(amax, names)
    assert table[outlier] is None and table["text_model.layers.0.mlp.down_proj"] == 1.0
    assert table["vision_model.encoder.layers.0.mlp.fc1"] is None
    with pytest.raises(RuntimeError, match="no input"):
        calibration.scale_table({}, names)
    with pytest.raises(SystemExit):
        calibration.main(["calibrate"])


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16", quantization="fp8")
def test_tiny_fp8_engine(tmp_path):
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    from families.colultravbert.graph import export_plan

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
    with torch.inference_mode():
        expected = block(value)
        block.up = q.FP8Linear(block.up, float(value.abs().max()) / 448)
        hidden = torch.nn.functional.gelu(block.up(value.half()))
        block.down = q.FP8Linear(block.down, float(hidden.abs().max()) / 448)
    plan = export_plan(
        block, (value,), ("pixel_values",), "image_features", tmp_path, detailed=True
    )
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "fp8" in info.lower()
    context = engine.create_execution_context()
    source, result = value.cuda(), torch.empty(1, 16, 64, device="cuda")
    context.set_tensor_address("pixel_values", source.data_ptr())
    context.set_tensor_address("image_features", result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    cosine = torch.nn.functional.cosine_similarity(result.cpu().flatten(), expected.flatten(), 0)
    assert cosine > 0.99
