# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the HunyuanVideo 1.5 denoiser: recipe, scales, rejected inputs, tiny engine."""

import json
from pathlib import Path
import statistics
from types import SimpleNamespace

import numpy as np
import pytest

from families.hunyuan_video1_5 import calibrate_fp8_scales, quantization
from families.hunyuan_video1_5.quantization import (
    ACTIVATION_SCALES_FILENAME,
    IDENTITY_TENSOR,
    RECIPE,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    denoiser_quantization,
    kind,
    projections,
    quantize_fp8_weight,
    scale_key,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
CONFIG = {"num_attention_heads": 16, "attention_head_dim": 128, "num_layers": 54}
KEY = "hunyuan_video1_5-h2048-l54"


def _weights(identity=None, extra=()):
    bias = np.zeros(2048, np.float32)
    bias[:8] = SCALES[KEY]["identity"] if identity is None else identity
    weights = {IDENTITY_TENSOR: bias}
    for name in projections(54):
        weights[f"{name}.weight"] = np.ones((4, 16), np.float32)
    for name in extra:
        weights[name] = np.ones(1, np.float32)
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
    assert list(SCALES) == [KEY] == [scale_key(CONFIG)]
    identity = SCALES[KEY]["identity"]
    assert len(identity) == 8 and all(float(np.float32(value)) == value for value in identity)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == set(projections(54))
    for stem in RECIPE:
        values = [v for name, v in entry.items() if name.endswith("." + stem)]
        assert len(values) == 50
        assert all(v is not None and np.isfinite(v) and v > 0 for v in values)
        assert max(values) < quantization.OUTLIER_RATIO * statistics.median(values)


def test_recipe_quantizes_every_listed_projection_of_the_inner_blocks():
    recipe = denoiser_quantization(_weights(), CONFIG, "fp8")
    assert recipe.input_scales == SCALES[KEY]["scales"]
    assert len(recipe.input_scales) == 50 * len(RECIPE)
    assert recipe.quantized("transformer_blocks.2.ff.net.0.proj")
    assert recipe.quantized("transformer_blocks.51.attn.to_v")
    for name in (
        "transformer_blocks.0.ff.net.0.proj",
        "transformer_blocks.1.attn.to_q",
        "transformer_blocks.52.ff.net.2",
        "transformer_blocks.53.attn.to_q",
        "transformer_blocks.5.attn.to_out.0",
        "transformer_blocks.5.attn.to_add_out",
        "transformer_blocks.5.norm1.linear",
        "transformer_blocks.5.norm1_context.linear",
        "context_embedder.token_refiner.refiner_blocks.0.attn.to_q",
        "context_embedder_2.linear_1",
        "x_embedder.proj",
        "proj_out",
    ):
        assert not recipe.quantized(name)


def test_outlier_rule_and_missing_calibration():
    names = projections(54)
    amax = {name: 10.0 for name in names}
    first = f"transformer_blocks.3.{RECIPE[0]}"
    amax[first] = 201.0
    amax[f"transformer_blocks.4.{RECIPE[0]}"] = 199.0
    scales = calibrate_fp8_scales.scales_from_amax(amax, names)
    assert scales[first] is None
    assert scales[f"transformer_blocks.4.{RECIPE[0]}"] == pytest.approx(199.0 / 448)
    assert sum(value is None for value in scales.values()) == 1
    assert kind(first) == kind(f"transformer_blocks.40.{RECIPE[0]}")
    del amax[first]
    with pytest.raises(RuntimeError, match="no input"):
        calibrate_fp8_scales.scales_from_amax(amax, names)


def test_calibration_cli_requires_a_model_dir():
    assert len(calibrate_fp8_scales.PROMPTS) == len(set(calibrate_fp8_scales.PROMPTS)) >= 16
    with pytest.raises(SystemExit):
        calibrate_fp8_scales.main([])


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    name = f"transformer_blocks.3.{RECIPE[0]}"
    for broken, error in (
        (lambda entry: entry.pop(name), "no entry"),
        (lambda entry: entry.update({name: 0.0}), "positive"),
        (lambda entry: entry.update({name: float("nan")}), "positive"),
        (lambda entry: entry.update({name: True}), "positive"),
        (lambda entry: entry.update({name: "0.1"}), "positive"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: entry)
        with pytest.raises(ValueError, match=error):
            denoiser_quantization(_weights(), CONFIG, "fp8")
    entry = dict(SCALES[KEY]["scales"])
    entry[name] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: entry)
    assert not denoiser_quantization(_weights(), CONFIG, "fp8").quantized(name)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: {})
    with pytest.raises(ValueError, match="no entry"):
        denoiser_quantization(_weights(), CONFIG, "fp8")


def test_other_checkpoints_configs_and_formats_are_rejected():
    identity = list(SCALES[KEY]["identity"])
    identity[2] += 1e-2
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        denoiser_quantization(_weights(identity), CONFIG, "fp8")
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        denoiser_quantization(_weights(), dict(CONFIG, num_layers=40), "fp8")
    with pytest.raises(ValueError, match="already quantized"):
        denoiser_quantization(
            _weights(extra=["transformer_blocks.0.ff.net.2.weight_scale"]), CONFIG, "fp8"
        )
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            denoiser_quantization(_weights(), CONFIG, unsupported)


@pytest.mark.parametrize(
    "routes, route",
    [("peep:match_dual_gemm,peep:other", "-peep:match_dual_gemm=off"), ("peep:other", "")],
)
def test_fused_dual_gemm_kernel_is_turned_off_when_the_knob_is_listed(routes, route):
    trt = pytest.importorskip("tensorrt")

    config = SimpleNamespace(all_build_routes=routes, build_route="", profiling_verbosity=None)
    QuantContext({}).configure(config)
    assert config.build_route == route
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


@pytest.mark.parametrize("quantization_name", ["int8", "nvfp4"])
def test_build_rejects_unsupported_quantization(tmp_path, quantization_name):
    from families.hunyuan_video1_5.model import build

    request = SimpleNamespace(
        model_dir=tmp_path,
        task="text_to_video",
        backend="trt",
        precision="bf16",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        mtp_seq_len=None,
        graph_transform=None,
        fp32_layers=(),
        quantization=quantization_name,
        dynamic_kv_cache=False,
    )
    with pytest.raises(ValueError, match="option"):
        build(request, None)


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_linear_engine_matches_the_bf16_product():
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from families.hunyuan_video1_5 import trt_ops as ops

    rng = np.random.default_rng(1)
    weight = (rng.standard_normal((64, 32)) * 0.05).astype(np.float32)
    bias = rng.standard_normal(64).astype(np.float32)
    x = rng.standard_normal((16, 32)).astype(np.float32)
    graph = ops.create_graph(verbose=False, workspace_bytes=1 << 30, optimization_level=3)
    network = graph.network
    source = network.add_input("x", trt.float32, x.shape)
    quant = QuantContext({"transformer_blocks.2.ff.net.2": float(np.abs(x).max()) / 448})
    y = quant.linear(graph, source, weight, bias, "transformer_blocks.2.ff.net.2")
    assert y.dtype == trt.bfloat16
    result = ops.cast(graph, y, ops.FP32)
    result.name = "result"
    network.mark_output(result)
    layers = [network.get_layer(i).type for i in range(network.num_layers)]
    assert layers.count(trt.LayerType.QUANTIZE) == 1
    assert layers.count(trt.LayerType.DEQUANTIZE) == 2
    quant.configure(graph.config)
    plan = ops.serialize(graph, "test")
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    source_tensor = torch.from_numpy(x).cuda()
    output = torch.empty((16, 64), device="cuda", dtype=torch.float32)
    context.set_tensor_address("x", source_tensor.data_ptr())
    context.set_tensor_address("result", output.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    expected = x @ weight.T + bias
    actual = output.cpu().numpy()
    assert np.isfinite(actual).all()
    relative = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert relative < 0.05
