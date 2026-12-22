# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Lumina 2 denoiser: recipe, scales, rejected inputs, tiny engine."""

import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.lumina2 import calibrate_fp8_scales, quantization
from families.lumina2.quantization import (
    ACTIVATION_SCALES_FILENAME,
    IDENTITY_TENSOR,
    RECIPE,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    denoiser_quantization,
    quantize_fp8_weight,
    quantized_names,
    scale_key,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "lumina2-h2304-l26"


def _weights(identity=None):
    bias = np.zeros(2304, np.float32)
    bias[:8] = SCALES[KEY]["identity"] if identity is None else identity
    weights = {IDENTITY_TENSOR: bias}
    for name in quantized_names():
        weights[f"{name}.weight"] = np.ones((4, 16), np.float32)
    return weights


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import ml_dtypes

    rng = np.random.default_rng(0)
    weight = rng.standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale * 2**-9)


def test_fp8_weight_scale_has_a_floor_and_rejects_nonfinite_weights():
    packed, scale = quantize_fp8_weight(np.zeros((4, 16), np.float32))
    assert scale == WEIGHT_SCALE_FLOOR > 0 and not packed.any()
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_recipe_projection_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(2304, 26)]
    identity = SCALES[KEY]["identity"]
    assert len(identity) == 8 and all(float(np.float32(value)) == value for value in identity)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == set(quantized_names())
    for stem in RECIPE:
        kind = [v for name, v in entry.items() if name.endswith("." + stem)]
        assert all(v is not None and np.isfinite(v) and v > 0 for v in kind)
        assert max(kind) < calibrate_fp8_scales.OUTLIER_RATIO * statistics.median(kind)


def test_recipe_quantizes_every_listed_projection_of_every_joint_layer():
    recipe = denoiser_quantization(_weights(), "fp8")
    assert recipe.input_scales == SCALES[KEY]["scales"]
    assert len(recipe.input_scales) == 26 * len(RECIPE) == 156
    assert recipe.quantized("layers.0.attn.to_q") and recipe.quantized("layers.25.feed_forward.linear_2")
    for name in (
        "layers.5.attn.to_out.0",
        "layers.5.norm1.linear",
        "context_refiner.0.attn.to_q",
        "noise_refiner.1.feed_forward.linear_1",
        "x_embedder",
        "norm_out.linear_2",
        "time_caption_embed.caption_embedder.1",
    ):
        assert not recipe.quantized(name)


def test_outlier_rule_and_missing_calibration():
    amax = {name: 10.0 for name in quantized_names()}
    first = f"layers.3.{RECIPE[0]}"
    amax[first] = 201.0
    amax[f"layers.4.{RECIPE[0]}"] = 199.0
    scales = calibrate_fp8_scales.scales_from_amax(amax)
    assert scales[first] is None
    assert scales[f"layers.4.{RECIPE[0]}"] == pytest.approx(199.0 / 448)
    assert sum(value is None for value in scales.values()) == 1
    del amax[first]
    with pytest.raises(ValueError, match="no input"):
        calibrate_fp8_scales.scales_from_amax(amax)


def test_calibration_cli_requires_a_model_dir():
    assert len(calibrate_fp8_scales.PROMPTS) >= 32
    with pytest.raises(SystemExit):
        calibrate_fp8_scales.main([])


def test_null_scale_keeps_a_projection_bf16(monkeypatch):
    entry = dict(SCALES[KEY]["scales"])
    entry["layers.0.feed_forward.linear_2"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: entry)
    recipe = denoiser_quantization(_weights(), "fp8")
    assert not recipe.quantized("layers.0.feed_forward.linear_2")
    assert len(recipe.input_scales) == 155


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    name = f"layers.3.{RECIPE[0]}"
    for broken, error in (
        (lambda entry: entry.pop(name), "no entry"),
        (lambda entry: entry.update({name: 0.0}), "positive"),
        (lambda entry: entry.update({name: float("nan")}), "positive"),
        (lambda entry: entry.update({name: True}), "positive"),
        (lambda entry: entry.update({name: "0.1"}), "positive"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda *_, e=entry: e)
        with pytest.raises(ValueError, match=error):
            denoiser_quantization(_weights(), "fp8")
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: {})
    with pytest.raises(ValueError, match="no entry"):
        denoiser_quantization(_weights(), "fp8")


def test_other_checkpoints_and_formats_are_rejected():
    identity = list(SCALES[KEY]["identity"])
    identity[2] += 1e-2
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        denoiser_quantization(_weights(identity), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            denoiser_quantization(_weights(), unsupported)


@pytest.mark.parametrize(
    "routes, route",
    [("peep:match_dual_gemm,peep:other", "-peep:match_dual_gemm=off"), ("peep:other", "")],
)
def test_fused_dual_gemm_kernel_is_turned_off_when_the_knob_is_listed(routes, route):
    trt = pytest.importorskip("tensorrt")

    class Config:
        all_build_routes = routes
        build_route = ""
        profiling_verbosity = None

    config = Config()
    QuantContext({}).configure(config)
    assert config.build_route == route
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


@pytest.mark.parametrize(
    ("precision", "quantization_name", "message"),
    [("bf16", "int8", "quantization"), ("bf16", "nvfp4", "quantization"), ("fp32", "fp8", "bf16")],
)
def test_build_rejects_unsupported_quantization(tmp_path, precision, quantization_name, message):
    from families.lumina2.model import build
    from tensorrt_model_connect import BuildRequest

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="lumina2",
        task="text_to_image",
        precision=precision,
        quantization=quantization_name,
    )
    with pytest.raises(ValueError, match=message):
        build(request, writer=None)


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_linear_engine_matches_the_bf16_product():
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from families.lumina2.graph import Graph

    rng = np.random.default_rng(1)
    weight = (rng.standard_normal((64, 32)) * 0.05).astype(np.float32)
    x = rng.standard_normal((2, 16, 32)).astype(np.float32)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, "bf16")
    source = network.add_input("x", trt.float32, x.shape)
    quant = QuantContext({"layers.0.fc": float(np.abs(x).max()) / 448})
    y = quant.linear(graph, source, weight, "layers.0.fc")
    assert y.dtype == trt.bfloat16
    graph.output(y, "result")
    layers = [network.get_layer(i).type for i in range(network.num_layers)]
    assert layers.count(trt.LayerType.QUANTIZE) == 1
    assert layers.count(trt.LayerType.DEQUANTIZE) == 2
    config = builder.create_builder_config()
    quant.configure(config)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    source_tensor = torch.from_numpy(x).cuda()
    output = torch.empty((2, 16, 64), device="cuda", dtype=torch.float32)
    context.set_tensor_address("x", source_tensor.data_ptr())
    context.set_tensor_address("result", output.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    expected = x @ weight.T
    actual = output.cpu().numpy()
    assert np.isfinite(actual).all()
    relative = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert relative < 0.05
