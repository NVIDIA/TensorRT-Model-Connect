# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the PaddleOCR-VL vision encoder: recipe, scales, tiny engines."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from families.paddleocr_vl import calibrate_fp8_scales, quantization  # noqa: E402
from families.paddleocr_vl.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    identity_head,
    projection_names,
    quantize_fp8_weight,
    scale_key,
    vision_quantization,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "paddleocr_vl-vh1152-vl27-vi4304"
VISION = SimpleNamespace(hidden_size=1152, num_hidden_layers=27, intermediate_size=4304)


def _norm(head=None):
    """A vision post-layernorm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(1152, np.float32)
    norm[:8] = SCALES[KEY]["identity_head"] if head is None else head
    return norm


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    ml_dtypes = pytest.importorskip("ml_dtypes")
    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale * 2**-9)


def test_fp8_weight_scale_has_a_floor_and_rejects_nonfinite_weights():
    for weight in (np.zeros((4, 16), np.float32), np.full((4, 16), 1e-12, np.float32)):
        _, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR > 0
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_vision_projection_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(VISION)]
    head = SCALES[KEY]["identity_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == set(projection_names(27)) and len(entry) == 27 * 6
    assert all(value is not None and np.isfinite(value) and value > 0 for value in entry.values())


def test_recipe_quantizes_every_vision_projection_and_nothing_else():
    recipe = vision_quantization(VISION, _norm(), "fp8", "fp16")
    assert set(recipe.input_scales) == set(projection_names(27))
    assert all(
        name.startswith("visual.vision_model.encoder.layers.") for name in recipe.input_scales
    )
    assert {
        name.rsplit(".", 2)[-2] + "." + name.rsplit(".", 1)[-1] for name in recipe.input_scales
    } == set(PROJECTIONS)


def test_other_checkpoints_configs_quantizations_and_precisions_are_refused():
    with pytest.raises(NotImplementedError, match="no calibrated FP8"):
        vision_quantization(VISION, _norm([1.0] * 8), "fp8", "fp16")
    other = SimpleNamespace(hidden_size=1152, num_hidden_layers=12, intermediate_size=4304)
    with pytest.raises(NotImplementedError, match="no calibrated FP8"):
        vision_quantization(other, _norm(), "fp8", "fp16")
    with pytest.raises(ValueError, match="none or fp8"):
        vision_quantization(VISION, _norm(), "nvfp4", "fp16")
    with pytest.raises(ValueError, match="fp16 build"):
        vision_quantization(VISION, _norm(), "fp8", "fp32")


@pytest.mark.parametrize(
    ("value", "error"),
    [(None, "no entry"), (0.0, "finite and positive"), (float("inf"), "finite"), (True, "finite")],
)
def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch, value, error):
    scales = dict(SCALES[KEY]["scales"])
    name = "visual.vision_model.encoder.layers.3.mlp.fc2"
    if value is None:
        scales.pop(name)
    else:
        scales[name] = value
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises(ValueError, match=error):
        vision_quantization(VISION, _norm(), "fp8", "fp16")


def test_a_null_scale_keeps_its_projection_unquantized(monkeypatch):
    scales = dict(SCALES[KEY]["scales"])
    scales["visual.vision_model.encoder.layers.3.mlp.fc2"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    recipe = vision_quantization(VISION, _norm(), "fp8", "fp16")
    assert not recipe.quantized("visual.vision_model.encoder.layers.3.mlp.fc2")
    assert len(recipe.input_scales) == 27 * 6 - 1


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    scales = {name: 1.0 for name in projection_names(4)}
    scales["visual.vision_model.encoder.layers.3.mlp.fc2"] = 21.0
    scales["visual.vision_model.encoder.layers.2.self_attn.out_proj"] = 19.0
    kept = calibrate_fp8_scales.drop_outliers(scales)
    assert kept["visual.vision_model.encoder.layers.3.mlp.fc2"] is None
    assert kept["visual.vision_model.encoder.layers.2.self_attn.out_proj"] == 19.0
    assert sum(value is None for value in kept.values()) == 1


def test_calibration_names_map_vision_projections_and_skip_other_modules():
    assert (
        calibrate_fp8_scales.projection_name(
            "model.visual.vision_model.encoder.layers.5.self_attn.out_proj"
        )
        == "visual.vision_model.encoder.layers.5.self_attn.out_proj"
    )
    for name in (
        "model.language_model.layers.3.mlp.down_proj",
        "model.language_model.layers.3.self_attn.q_proj",
        "model.projector.linear_1",
        "model.visual.vision_model.head.mlp.fc1",
        "model.visual.vision_model.encoder.layers.5.mlp.fc1.input_quantizer",
        "lm_head",
    ):
        assert calibrate_fp8_scales.projection_name(name) is None


def test_calibration_cli_requires_a_checkpoint_and_images():
    with pytest.raises(SystemExit):
        calibrate_fp8_scales.main([])


def test_identity_head_reads_the_first_eight_values_as_float32():
    assert identity_head(np.arange(12, dtype=np.float16)) == [float(v) for v in range(8)]


def test_fp8_projection_needs_fp16_activations():
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    x = net.add_input("x", trt.float32, (4, 16))
    with pytest.raises(ValueError, match="FP16 activations"):
        QuantContext({"p": 1.0}).project(net, x, np.ones((8, 16), np.float32), "p")


def test_tiny_fp8_projection_engine_runs_an_fp8_gemm():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("The FP8 projection engine needs a CUDA GPU")
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((64, 128)).astype(np.float32) / 11
    x = rng.standard_normal((32, 128)).astype(np.float32)
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    quant = QuantContext({"p": float(np.abs(x).max()) / 448})
    quant.configure(options)
    source = net.add_cast(net.add_input("x", trt.float32, x.shape), trt.float16).get_output(0)
    out = net.add_cast(quant.project(net, source, weight, "p"), trt.float32).get_output(0)
    out.name = "y"
    net.mark_output(out)
    plan = builder.build_serialized_network(net, options)
    assert plan is not None
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info.upper() or "E4M3" in info.upper()
    context = engine.create_execution_context()
    inputs = torch.as_tensor(x).cuda()
    result = torch.empty((32, 64), device="cuda")
    context.set_tensor_address("x", inputs.data_ptr())
    context.set_tensor_address("y", result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    expected = x @ weight.T
    error = np.linalg.norm(result.cpu().numpy() - expected) / np.linalg.norm(expected)
    assert error < 0.08, error


def test_other_quantizations_are_refused_before_reading_the_checkpoint(tmp_path):
    from families.paddleocr_vl import model

    request = SimpleNamespace(
        dynamic_kv_cache=False,
        task="images_text_to_text",
        backend="trt",
        precision="fp16",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        quantization="int4",
        fp32_layers=(),
        video_num_frames=None,
        mtp_seq_len=None,
        model_dir=str(tmp_path),
    )
    with pytest.raises(NotImplementedError):
        model.build(request, writer=None)
