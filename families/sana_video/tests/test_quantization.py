# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the SANA-Video denoiser: recipe, scales, rejected inputs, tiny engine."""

import gc
import json
from pathlib import Path

import numpy as np
import pytest

from families.sana_video import calibrate_fp8_scales, quantization
from families.sana_video.quantization import (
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
CONFIG = {"num_attention_heads": 20, "attention_head_dim": 112, "num_layers": 20}
KEY = "sana_video-h2240-l20"


def _weights(identity=None):
    bias = np.zeros(2240, np.float32)
    bias[:8] = SCALES[KEY]["identity"] if identity is None else identity
    return {IDENTITY_TENSOR: bias}


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import ml_dtypes

    rng = np.random.default_rng(0)
    weight = rng.standard_normal((32, 48, 1, 1)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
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
    assert set(quantized_names()) <= set(entry)
    for name in quantized_names():
        assert entry[name] is not None and np.isfinite(entry[name]) and entry[name] > 0


def test_recipe_quantizes_every_listed_projection_of_every_block():
    recipe = denoiser_quantization(_weights(), CONFIG, "fp8")
    assert set(recipe.input_scales) == set(quantized_names())
    assert len(recipe.input_scales) == 20 * len(RECIPE)
    for stem in RECIPE:
        assert recipe.quantized(f"transformer_blocks.0.{stem}")
        assert recipe.quantized(f"transformer_blocks.19.{stem}")
    for name in (
        "transformer_blocks.3.attn2.to_out.0",
        "transformer_blocks.3.ff.conv_depth",
        "transformer_blocks.3.ff.conv_temp",
        "patch_embedding",
        "caption_projection.linear_1",
        "proj_out",
    ):
        assert not recipe.quantized(name)


def test_null_scale_keeps_a_projection_in_the_build_precision(monkeypatch):
    entry = dict(SCALES[KEY]["scales"])
    name = quantized_names()[0]
    entry[name] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: entry)
    recipe = denoiser_quantization(_weights(), CONFIG, "fp8")
    assert not recipe.quantized(name)
    assert len(recipe.input_scales) == 20 * len(RECIPE) - 1


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    name = quantized_names()[3]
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
            denoiser_quantization(_weights(), CONFIG, "fp8")


def test_other_checkpoints_and_formats_are_rejected():
    identity = list(SCALES[KEY]["identity"])
    identity[2] += 1e-2
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        denoiser_quantization(_weights(identity), CONFIG, "fp8")
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        denoiser_quantization(_weights(), {**CONFIG, "num_layers": 28}, "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            denoiser_quantization(_weights(), CONFIG, unsupported)


def test_calibration_helpers():
    torch = pytest.importorskip("torch")
    assert calibrate_fp8_scales.calibratable(
        "transformer_blocks.0.attn1.to_q", torch.nn.Linear(2, 2)
    )
    assert calibrate_fp8_scales.calibratable(
        "transformer_blocks.0.ff.conv_point", torch.nn.Conv2d(2, 2, 1)
    )
    assert not calibrate_fp8_scales.calibratable(
        "transformer_blocks.0.ff.conv_depth", torch.nn.Conv2d(2, 2, 3, groups=2)
    )
    assert not calibrate_fp8_scales.calibratable("proj_out", torch.nn.Linear(2, 2))
    assert calibrate_fp8_scales.scale_table({"b": 896.0, "a": 0.0}) == {"a": None, "b": 2.0}
    assert len(set(calibrate_fp8_scales.PROMPTS)) == len(calibrate_fp8_scales.PROMPTS) >= 16
    with pytest.raises(SystemExit):
        calibrate_fp8_scales.main([])


@pytest.mark.parametrize(
    ("precision", "quantization_name", "message"),
    [("bf16", "int8", "fp8 quantization only"), ("fp32", "fp8", "requires precision=bf16")],
)
def test_build_rejects_unsupported_quantization(tmp_path, precision, quantization_name, message):
    from families.sana_video.model import build
    from tensorrt_model_connect import BuildRequest

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="sana_video",
        task="text_to_video",
        precision=precision,
        quantization=quantization_name,
    )
    with pytest.raises(ValueError, match=message):
        build(request, writer=None)


def _run(network, builder, quant, inputs, output_shape):
    import tensorrt as trt
    import torch

    config = builder.create_builder_config()
    quant.configure(config)
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    tensors = {name: torch.from_numpy(value).cuda() for name, value in inputs.items()}
    output = torch.empty(output_shape, device="cuda", dtype=torch.float32)
    for name, tensor in {**tensors, "result": output}.items():
        context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return output.cpu().numpy()


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("kind", ["linear", "conv"])
def test_tiny_fp8_engine_matches_the_bf16_product(kind):
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from families.sana_video.graph import Graph

    rng = np.random.default_rng(1)
    if kind == "linear":
        weight = (rng.standard_normal((64, 32)) * 0.05).astype(np.float32)
        x = rng.standard_normal((1, 16, 32)).astype(np.float32)
        expected = x @ weight.T
    else:
        weight = (rng.standard_normal((64, 32, 1, 1)) * 0.05).astype(np.float32)
        x = rng.standard_normal((2, 32, 4, 4)).astype(np.float32)
        expected = np.einsum("oc,nchw->nohw", weight[:, :, 0, 0], x)
    builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, "bf16")
    source = graph.cast(network.add_input("x", trt.float32, x.shape), trt.bfloat16)

    def define():
        # The context is dropped before the build: the graph must keep the FP8 buffers.
        quant = QuantContext({"transformer_blocks.0.p": float(np.abs(x).max()) / 448})
        project = quant.linear if kind == "linear" else quant.conv
        return project(graph, source, weight, "transformer_blocks.0.p")

    y = define()
    gc.collect()
    clobber = [np.full(weight.size, 0xFF, np.uint8) for _ in range(64)]  # e4m3 NaN bytes
    assert y.dtype == trt.bfloat16
    result = graph.cast(y, trt.float32)
    result.name = "result"
    network.mark_output(result)
    layers = [network.get_layer(i).type for i in range(network.num_layers)]
    assert layers.count(trt.LayerType.QUANTIZE) == 1
    assert layers.count(trt.LayerType.DEQUANTIZE) == 2
    actual = _run(network, builder, QuantContext({}), {"x": x}, expected.shape)
    del clobber
    assert np.isfinite(actual).all()
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 0.05
