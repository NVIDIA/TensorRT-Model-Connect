# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 and NVFP4 self-quantization of the Allegro transformer: recipe, scales, rejected inputs,
tiny engines."""

import json
from pathlib import Path
import statistics
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from families.allegro import calibrate_fp8_scales, quantization
from families.allegro.quantization import (
    ACTIVATION_SCALES_FILENAME,
    EDGE_BLOCKS,
    IDENTITY_TENSOR,
    NVFP4_RECIPE,
    RECIPE,
    SCALE_KEY,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    kind,
    projections,
    quantize_fp8_weight,
    quantize_nvfp4_weight,
    transformer_quantization,
)
from families.allegro.transformer_builder import BLOCKS

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
INNER = BLOCKS - 2 * EDGE_BLOCKS


class _Weights(dict):
    def names(self):
        return tuple(self)


def _weights(identity=None, extra=()):
    bias = np.zeros(2304, np.float32)
    bias[:8] = SCALES[SCALE_KEY]["identity"] if identity is None else identity
    weights = _Weights({IDENTITY_TENSOR: bias})
    for name in extra:
        weights[name] = np.ones(1, np.float32)
    return weights


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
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
    assert list(SCALES) == [SCALE_KEY] == ["allegro-h2304-l32"]
    identity = SCALES[SCALE_KEY]["identity"]
    assert len(identity) == 8 and all(float(np.float32(value)) == value for value in identity)
    entry = SCALES[SCALE_KEY]["scales"]
    assert set(entry) == set(projections())
    for stem in RECIPE:
        values = [v for name, v in entry.items() if name.endswith("." + stem)]
        assert len(values) == INNER
        assert all(v is not None and np.isfinite(v) and v > 0 for v in values)
        assert max(values) < quantization.OUTLIER_RATIO * statistics.median(values)


def test_recipe_quantizes_every_listed_projection_and_nothing_else():
    recipe = transformer_quantization(_weights(), "fp8")
    assert recipe.input_scales == SCALES[SCALE_KEY]["scales"]
    assert len(recipe.input_scales) == INNER * len(RECIPE)
    for stem in RECIPE:
        assert recipe.quantized(f"transformer_blocks.{EDGE_BLOCKS}.{stem}")
        assert recipe.quantized(f"transformer_blocks.{BLOCKS - EDGE_BLOCKS - 1}.{stem}")
    for name in (
        "transformer_blocks.5.attn1.to_out.0",
        "transformer_blocks.5.attn2.to_out.0",
        "transformer_blocks.5.attn2.to_k",
        "transformer_blocks.5.attn2.to_v",
        "caption_projection.linear_1",
        "adaln_single.linear",
        "adaln_single.emb.timestep_embedder.linear_1",
        "pos_embed.proj",
        "proj_out",
    ):
        assert not recipe.quantized(name)


def test_outlier_rule_and_missing_calibration():
    names = projections()
    amax = {name: 10.0 for name in names}
    first = f"transformer_blocks.3.{RECIPE[0]}"
    amax[first] = 201.0
    amax[f"transformer_blocks.4.{RECIPE[0]}"] = 199.0
    scales = calibrate_fp8_scales.scales_from_amax(amax, names)
    assert scales[first] is None
    assert scales[f"transformer_blocks.4.{RECIPE[0]}"] == pytest.approx(199.0 / 448)
    assert sum(value is None for value in scales.values()) == 1
    assert kind(first) == kind(f"transformer_blocks.20.{RECIPE[0]}")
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
        entry = dict(SCALES[SCALE_KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: entry)
        with pytest.raises(ValueError, match=error):
            transformer_quantization(_weights(), "fp8")
    entry = dict(SCALES[SCALE_KEY]["scales"])
    entry[name] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: entry)
    assert not transformer_quantization(_weights(), "fp8").quantized(name)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: {})
    with pytest.raises(ValueError, match="no entry"):
        transformer_quantization(_weights(), "fp8")


def test_other_checkpoints_and_formats_are_rejected():
    identity = list(SCALES[SCALE_KEY]["identity"])
    identity[2] += 1e-2
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        transformer_quantization(_weights(identity), "fp8")
    with pytest.raises(ValueError, match="already quantized"):
        transformer_quantization(
            _weights(extra=["transformer_blocks.0.ff.net.2.weight_scale"]), "fp8"
        )
    for unsupported in ("int4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            transformer_quantization(_weights(), unsupported)


E2M1 = np.asarray((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), np.float32)


def _dequantize_nvfp4(packed, block_scale, global_scale):
    codes = np.stack((packed & 0xF, packed >> 4), axis=-1).reshape(packed.shape[0], -1)
    values = E2M1[codes & 7] * np.where(codes & 8, -1.0, 1.0)
    scales = block_scale.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * global_scale
    return values * np.repeat(scales, 16, axis=1)


def test_nvfp4_weight_layout_scales_and_round_trip():
    rng = np.random.default_rng(2)
    weight = rng.standard_normal((8, 64)).astype(np.float32)
    weight[3, 16:32] = 0.0
    packed, block_scale, global_scale = quantize_nvfp4_weight(weight)
    assert packed.dtype == block_scale.dtype == np.uint8
    assert packed.shape == (8, 32) and block_scale.shape == (8, 4)
    assert global_scale == pytest.approx(float(np.abs(weight).max()) / 2688, rel=1e-6)
    assert block_scale[3, 1] == 0 and not packed[3, 8:16].any()
    restored = _dequantize_nvfp4(packed, block_scale, global_scale)
    # Rounding error is at most half the widest E2M1 gap (2 -> 1) times the block scale.
    step = block_scale.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * global_scale
    assert (np.abs(restored - weight) <= np.repeat(step, 16, axis=1) * 1.0 + 1e-7).all()
    relative = np.linalg.norm(restored - weight) / np.linalg.norm(weight)
    assert relative < 0.15


def test_nvfp4_codes_round_ties_to_even_and_pack_the_first_value_low():
    # Row 1 sets the per-tensor scale to 2688 / 2688 = 1; row 0 then has block scale 1.
    row = np.asarray([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -6.0] + [0.0] * 8, np.float32)
    anchor = np.zeros(16, np.float32)
    anchor[0] = 2688.0
    packed, block_scale, global_scale = quantize_nvfp4_weight(np.stack((row, anchor)))
    assert global_scale == 1.0
    assert block_scale[:, 0].view(ml_dtypes.float8_e4m3fn).astype(float).tolist() == [1.0, 448.0]
    codes = np.stack((packed[0] & 0xF, packed[0] >> 4), axis=-1).reshape(-1)
    # Midpoints round to the even code; the first value of a pair is the low nibble.
    assert codes[:8].tolist() == [0, 2, 2, 4, 4, 6, 6, 8 | 7]
    assert packed[0, 0] == 0 | (2 << 4)


def test_nvfp4_rejects_ragged_or_nonfinite_weights():
    with pytest.raises(ValueError, match="divisible"):
        quantize_nvfp4_weight(np.ones((4, 24), np.float32))
    weight = np.ones((4, 16), np.float32)
    weight[0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_nvfp4_weight(weight)


def test_nvfp4_recipe_uses_fp4_for_the_feed_forward_and_fp8_elsewhere():
    recipe = transformer_quantization(_weights(), "nvfp4")
    assert recipe.input_scales == SCALES[SCALE_KEY]["scales"]
    assert recipe.nvfp4 == frozenset(projections(NVFP4_RECIPE))
    assert len(recipe.nvfp4) == INNER * len(NVFP4_RECIPE)
    assert set(NVFP4_RECIPE) < set(RECIPE)
    assert not transformer_quantization(_weights(), "fp8").nvfp4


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


@pytest.mark.parametrize("quantization_name", ["int8", "int4"])
def test_build_rejects_unsupported_quantization(tmp_path, quantization_name):
    from families.allegro.model import build

    request = SimpleNamespace(
        model_dir=tmp_path,
        task="text_to_video",
        backend="trt",
        precision="bf16",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        mtp_seq_len=None,
        fp32_layers=(),
        quantization=quantization_name,
        dynamic_kv_cache=False,
    )
    with pytest.raises(ValueError, match="native precision"):
        build(request, None)


def _run_tiny_linear(trt, torch, quant, name, x, weight, bias):
    from families.allegro.graph_ops import Graph

    builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    graph = Graph(network, "bf16")
    source = network.add_input("x", trt.float32, x.shape)
    y = quant.linear(graph, source, weight, bias, name)
    assert y.dtype == trt.bfloat16
    result = graph.cast(y, trt.float32)
    result.name = "result"
    network.mark_output(result)
    layers = [network.get_layer(i).type for i in range(network.num_layers)]
    quant.configure(config)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    source_tensor = torch.from_numpy(x).cuda()
    output = torch.empty(x.shape[:-1] + (weight.shape[0],), device="cuda", dtype=torch.float32)
    context.set_tensor_address("x", source_tensor.data_ptr())
    context.set_tensor_address("result", output.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    actual = output.cpu().numpy()
    assert np.isfinite(actual).all()
    expected = x @ weight.T + bias
    return layers, np.linalg.norm(actual - expected) / np.linalg.norm(expected)


def _tiny_problem():
    rng = np.random.default_rng(1)
    weight = (rng.standard_normal((64, 32)) * 0.05).astype(np.float32)
    bias = rng.standard_normal(64).astype(np.float32)
    x = rng.standard_normal((1, 16, 32)).astype(np.float32)
    return x, weight, bias


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_linear_engine_matches_the_bf16_product():
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    x, weight, bias = _tiny_problem()
    name = f"transformer_blocks.{EDGE_BLOCKS}.ff.net.2"
    quant = QuantContext({name: float(np.abs(x).max()) / 448})
    layers, relative = _run_tiny_linear(trt, torch, quant, name, x, weight, bias)
    assert layers.count(trt.LayerType.QUANTIZE) == 1
    assert layers.count(trt.LayerType.DEQUANTIZE) == 2
    assert relative < 0.05


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_nvfp4_linear_engine_matches_the_bf16_product():
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("NVFP4 needs a Blackwell GPU")
    x, weight, bias = _tiny_problem()
    name = f"transformer_blocks.{EDGE_BLOCKS}.ff.net.2"
    quant = QuantContext({name: float(np.abs(x).max()) / 448}, frozenset({name}))
    layers, relative = _run_tiny_linear(trt, torch, quant, name, x, weight, bias)
    assert layers.count(trt.LayerType.DYNAMIC_QUANTIZE) == 1
    assert layers.count(trt.LayerType.QUANTIZE) == 0
    assert relative < 0.2
