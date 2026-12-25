# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import ml_dtypes
import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.got_ocr2 import calibrate_scales
from families.got_ocr2.checkpoint import LANGUAGE
from families.got_ocr2.model import build
from tools.variant_coverage import covers_variant
from families.got_ocr2.quantization import (
    FP8_MAX,
    IDENTITY,
    MIN_SCALE,
    PROJECTIONS,
    SCALES_PATH,
    fingerprint,
    identity,
    load_scales,
    projection_names,
    quantize_weight,
)

PUBLISHED = {
    "got_ocr2": "got_ocr2-h1024-l24-i2816",
    "pp_chart2table": "pp_chart2table-h1024-l24-i2816",
}


def test_weight_scale_and_round_trip():
    weight = np.random.default_rng(0).normal(0, 0.02, (64, 32)).astype(np.float32)
    weight[3, 5] = -0.3
    packed, scale = quantize_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(0.3 / FP8_MAX)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 0.3 / 16
    assert restored[3, 5] == pytest.approx(-0.3)


def test_zero_and_nonfinite_weights():
    packed, scale = quantize_weight(np.zeros((4, 16), np.float32))
    assert scale == MIN_SCALE and not packed.any()
    with pytest.raises(ValueError, match="non-finite"):
        quantize_weight(np.array([[np.nan, 1.0]], np.float32))


def test_recipe_keeps_attention_output_vision_and_head_unquantized():
    names = projection_names()
    assert len(names) == len(set(names)) == 24 * len(PROJECTIONS) == 144
    assert all(name.startswith(LANGUAGE + "layers.") for name in names)
    assert not [name for name in names if "o_proj" in name]
    assert {model_type: fingerprint(model_type) for model_type in PUBLISHED} == PUBLISHED


@pytest.mark.parametrize("key", PUBLISHED.values())
def test_committed_scales_cover_the_published_checkpoints(key):
    entry = json.loads(SCALES_PATH.read_text())[key]
    assert len(entry["identity"]) == 8 and all(type(value) is float for value in entry["identity"])
    scales = entry["scales"]
    assert sorted(scales) == sorted(projection_names())
    assert all(
        type(value) is float and np.isfinite(value) and value > 0 for value in scales.values()
    )
    for projection in PROJECTIONS:
        values = [value for name, value in scales.items() if name.endswith(projection)]
        assert max(values) < 50 * np.median(values), projection


def _scale_file(tmp_path, scales=None):
    weights = {IDENTITY: np.linspace(0.5, 1.5, 16, dtype=np.float32)}
    entry = {
        "identity": identity(weights),
        "scales": scales or {name: 0.01 for name in projection_names()},
    }
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({fingerprint("got_ocr2"): entry}))
    return path, weights


def test_load_scales_accepts_the_calibrated_checkpoint(tmp_path):
    path, weights = _scale_file(tmp_path)
    assert load_scales("got_ocr2", weights, path) == {name: 0.01 for name in projection_names()}


def test_load_scales_rejects_other_models_and_checkpoints(tmp_path):
    path, weights = _scale_file(tmp_path)
    with pytest.raises(ValueError, match="calibrate_scales.py"):
        load_scales("pp_chart2table", weights, path)
    with pytest.raises(ValueError, match="another checkpoint"):
        load_scales("got_ocr2", {IDENTITY: weights[IDENTITY] + np.float32(1e-3)}, path)


@pytest.mark.parametrize(
    "bad", [None, 0.0, -1.0, float("inf"), float("nan"), True, "0.1", "missing"]
)
def test_load_scales_rejects_bad_values(tmp_path, bad):
    names = projection_names()
    scales = {name: 0.01 for name in names}
    if bad == "missing":
        del scales[names[3]]
    else:
        scales[names[3]] = bad
    path, weights = _scale_file(tmp_path, scales)
    with pytest.raises(ValueError, match="positive number"):
        load_scales("got_ocr2", weights, path)


def test_fp8_build_options_are_checked_before_weights(tmp_path):
    request = BuildRequest(
        tmp_path,
        tmp_path / "out.bundle",
        "got_ocr2",
        "images_text_to_text",
        "fp16",
        quantization="fp8",
    )
    with pytest.raises(ValueError, match="precision fp16"):
        build(replace(request, precision="fp32"), None)
    for quantization in ("int8", "nvfp4"):
        with pytest.raises(ValueError, match="none or fp8"):
            build(replace(request, quantization=quantization), None)


def test_quantized_checkpoint_is_refused(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "got_ocr2", "quantization_config": {"quant_method": "fp8"}})
    )
    request = BuildRequest(
        tmp_path,
        tmp_path / "out.bundle",
        "got_ocr2",
        "images_text_to_text",
        "fp16",
        quantization="fp8",
    )
    with pytest.raises(ValueError, match="already quantized"):
        build(request, None)


def test_calibration_names_and_splits():
    assert (
        calibrate_scales.projection_name("model.language_model.layers.23.mlp.down_proj")
        == LANGUAGE + "layers.23.mlp.down_proj"
    )
    assert (
        calibrate_scales.projection_name("model.language_model.layers.0.self_attn.o_proj")
        is not None
    )
    for other in (
        "lm_head",
        "model.vision_tower.layers.0.mlp.lin1",
        "model.language_model.layers.0.mlp",
        "model.multi_modal_projector.linear",
    ):
        assert calibrate_scales.projection_name(other) is None
    items = list(range(100))
    calibration = calibrate_scales.select(items, 24, 64)
    assert len(calibration) == 64 and not set(calibration) & set(
        calibrate_scales.select(items, 0, 24)
    )


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16", quantization="fp8")
def test_fp8_projection_runs_fp8_and_matches_fp16():
    import tensorrt as trt
    import torch

    from families.got_ocr2.graph import Graph, create_network, serialize
    from families.got_ocr2.quantization import QuantContext

    rng = np.random.default_rng(0)
    weights = {
        "proj.weight": rng.normal(0, 0.05, (96, 64)).astype(np.float32),
        "proj.bias": rng.normal(0, 0.1, 96).astype(np.float32),
    }
    inputs = torch.from_numpy(rng.normal(0, 1, (1, 7, 64)).astype(np.float32)).cuda()
    outputs = {}
    for label, quant in (
        ("fp16", None),
        ("fp8", QuantContext({"proj": float(inputs.abs().max()) / FP8_MAX})),
    ):
        logger, builder, network, settings = create_network()
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        graph = Graph(network, weights, "fp16", quant)
        value = network.add_input("value", trt.float32, (1, 7, 64))
        graph.mark(graph.linear(value, "proj", bias=True), "out")
        engine = trt.Runtime(logger).deserialize_cuda_engine(
            serialize(builder, network, settings, None, graph.buffers)
        )
        layers = engine.create_engine_inspector().get_engine_information(
            trt.LayerInformationFormat.JSON
        )
        assert ("FP8" in layers) == (quant is not None)
        context = engine.create_execution_context()
        result = torch.empty(1, 7, 96, device="cuda")
        assert context.set_tensor_address("value", inputs.data_ptr())
        assert context.set_tensor_address("out", result.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs[label] = result.cpu()
    expected = inputs.cpu() @ torch.from_numpy(weights["proj.weight"]).T + torch.from_numpy(
        weights["proj.bias"]
    )
    assert torch.isfinite(outputs["fp8"]).all()
    torch.testing.assert_close(outputs["fp16"], expected, atol=2e-2, rtol=2e-2)
    assert (
        torch.nn.functional.cosine_similarity(outputs["fp8"].flatten(), expected.flatten(), 0)
        > 0.995
    )
