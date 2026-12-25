# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Lumina-Next denoiser: recipe, scales, rejected inputs, tiny engine."""

import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.lumina import calibrate_fp8_scales, quantization
from families.lumina.quantization import (
    ACTIVATION_SCALES_FILENAME,
    BLOCKS,
    IDENTITY_TENSOR,
    QUANTIZED_BLOCKS,
    RECIPE,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    denoiser_quantization,
    quantize_fp8_weight,
    quantized_names,
    scale_key,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "lumina-h2304-l24"


class Weights:
    """A ``ComponentWeights`` stand-in holding numpy arrays."""

    def __init__(self, tensors):
        self.files = dict(tensors)

    def get(self, name, shape):
        value = self.files[name]
        assert value.shape == tuple(shape)
        return value


def _weights(identity=None, extra=()):
    bias = np.zeros(2304, np.float32)
    bias[:8] = SCALES[KEY]["identity"] if identity is None else identity
    tensors = {IDENTITY_TENSOR: bias}
    for name in extra:
        tensors[name] = np.ones(1, np.float32)
    return Weights(tensors)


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
    assert list(SCALES) == [KEY] == [scale_key(2304, 24)]
    identity = SCALES[KEY]["identity"]
    assert len(identity) == 8 and all(float(np.float32(value)) == value for value in identity)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == set(quantized_names())
    for stem in RECIPE:
        kind = [v for name, v in entry.items() if name.endswith("." + stem)]
        assert all(v is not None and np.isfinite(v) and v > 0 for v in kind)
        assert max(kind) < calibrate_fp8_scales.OUTLIER_RATIO * statistics.median(kind)


def test_recipe_quantizes_every_listed_projection_of_every_block():
    recipe = denoiser_quantization(_weights(), "fp8")
    assert recipe.input_scales == SCALES[KEY]["scales"]
    assert len(recipe.input_scales) == len(QUANTIZED_BLOCKS) * len(RECIPE) == 36
    first, last = QUANTIZED_BLOCKS[0], QUANTIZED_BLOCKS[-1]
    for stem in RECIPE:
        assert recipe.quantized(f"layers.{first}.{stem}") and recipe.quantized(
            f"layers.{last}.{stem}"
        )
    kept = [
        "layers.10.attn1.to_q",
        "layers.10.attn1.to_k",
        "layers.10.attn2.to_q",
        "layers.10.feed_forward.linear_1",
        "layers.10.feed_forward.linear_3",
        "layers.5.attn2.to_k",
        "layers.5.attn2.to_v",
        "layers.5.norm1.linear",
        "patch_embedder.proj",
        "norm_out.linear_1",
        "norm_out.linear_2",
        "time_caption_embed.caption_embedder.1",
    ]
    kept += [f"layers.{i}.{RECIPE[0]}" for i in range(BLOCKS) if i not in QUANTIZED_BLOCKS]
    for name in kept:
        assert not recipe.quantized(name)


def test_outlier_rule_and_missing_calibration():
    amax = {name: 10.0 for name in quantized_names()}
    first = f"layers.{QUANTIZED_BLOCKS[0]}.{RECIPE[0]}"
    second = f"layers.{QUANTIZED_BLOCKS[1]}.{RECIPE[0]}"
    amax[first] = 201.0
    amax[second] = 199.0
    scales = calibrate_fp8_scales.scales_from_amax(amax)
    assert scales[first] is None
    assert scales[second] == pytest.approx(199.0 / 448)
    assert sum(value is None for value in scales.values()) == 1
    del amax[first]
    with pytest.raises(ValueError, match="no input"):
        calibrate_fp8_scales.scales_from_amax(amax)


def test_calibration_cli_requires_a_model_dir():
    assert len(calibrate_fp8_scales.PROMPTS) >= 32
    with pytest.raises(SystemExit):
        calibrate_fp8_scales.main([])


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    name = f"layers.{QUANTIZED_BLOCKS[1]}.{RECIPE[0]}"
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
            denoiser_quantization(_weights(), "fp8")
    entry = dict(SCALES[KEY]["scales"])
    entry[name] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: entry)
    assert not denoiser_quantization(_weights(), "fp8").quantized(name)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: {})
    with pytest.raises(ValueError, match="no entry"):
        denoiser_quantization(_weights(), "fp8")


def test_other_checkpoints_and_formats_are_rejected():
    identity = list(SCALES[KEY]["identity"])
    identity[2] += 1e-2
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        denoiser_quantization(_weights(identity), "fp8")
    with pytest.raises(ValueError, match="already quantized"):
        denoiser_quantization(
            _weights(extra=["layers.0.feed_forward.linear_1.weight_scale"]), "fp8"
        )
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


@pytest.mark.parametrize("quantization_name", ["int8", "nvfp4"])
def test_build_rejects_unsupported_quantization(tmp_path, quantization_name):
    from families.lumina.model import build
    from tensorrt_model_connect import BuildRequest

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="lumina",
        task="text_to_image",
        precision="bf16",
        quantization=quantization_name,
    )
    with pytest.raises(ValueError, match="quantization"):
        build(request, writer=None)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("source_type", ["bf16", "fp32"])
def test_tiny_fp8_projection_engine_matches_the_bf16_product(source_type):
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from families.lumina.graph import Graph

    rng = np.random.default_rng(1)
    weight = (rng.standard_normal((64, 32)) * 0.05).astype(np.float32)
    bias = rng.standard_normal(64).astype(np.float32)
    x = rng.standard_normal((1, 16, 32)).astype(np.float32)
    name = "layers.0.fc"
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    quant = QuantContext({name: float(np.abs(x).max()) / 448})
    graph = Graph(network, "bf16", quant)
    source = network.add_input("x", trt.float32, x.shape)
    # The SwiGLU product reaches the feed-forward output projection in FP32.
    tensor = source if source_type == "fp32" else graph.cast(source, trt.bfloat16)
    weights = Weights({name + ".weight": weight, name + ".bias": bias})
    y = graph.project(tensor, weights, name, 64, bias=True)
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
    output = torch.empty((1, 16, 64), device="cuda", dtype=torch.float32)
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
