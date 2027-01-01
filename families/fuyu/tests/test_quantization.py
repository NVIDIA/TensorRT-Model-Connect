# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 recipe, weight quantizer, build-time calibration inputs and tiny FP8 engines."""

import ml_dtypes
import numpy as np
import pytest

from families.fuyu import quantization
from families.fuyu.checkpoint import BF16, expected_shapes
from families.fuyu.config import FuyuConfig
from families.fuyu.quantization import (
    CALIBRATION_CAPACITY,
    CALIBRATION_GRIDS,
    CALIBRATION_NEW_TOKENS,
    CALIBRATION_PICTURES,
    PROJECTIONS,
    QuantContext,
    activation_scales,
    calibration_picture,
    calibration_samples,
    patch_values,
    projection_names,
    quantize_fp8_weight,
)

TINY = FuyuConfig(32, 64, 2, 2, 300, 64, 2, 1, 2, 3, 1e-5, 25000.0, 8)
PUBLISHED = FuyuConfig(4096, 16384, 64, 36, 262144, 16384, 30, 1, 2, 71011, 1e-5, 25000.0, 32)


def test_recipe_quantizes_every_decoder_projection():
    names = projection_names(PUBLISHED)
    assert len(names) == 144
    assert names[:4] == [f"layers.0.{stem}" for stem in PROJECTIONS]
    assert names[-1] == "layers.35.mlp.dense_4h_to_h"


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    rng = np.random.default_rng(0)
    weight = (rng.standard_normal((64, 48)) * 0.05).astype(BF16)
    packed, scale = quantize_fp8_weight(weight)
    reference = np.abs(weight.astype(np.float32)).max() / 448
    assert scale == pytest.approx(reference, rel=1e-6)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    error = np.abs(restored - weight.astype(np.float32)).max()
    assert error <= np.abs(weight.astype(np.float32)).max() / 16


def test_fp8_weight_scale_has_a_floor_and_rejects_nonfinite_weights():
    packed, scale = quantize_fp8_weight(np.zeros((16, 16), dtype=BF16))
    assert scale == quantization.WEIGHT_SCALE_FLOOR
    assert not packed.any()
    weight = np.ones((16, 16), dtype=np.float32)
    weight[3, 5] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight.astype(BF16))


def test_activation_scales_are_the_range_over_448():
    scales = activation_scales(
        {"layers.0.self_attn.dense": 896.0, "layers.0.mlp.dense_h_to_4h": 4.48}
    )
    assert scales == {
        "layers.0.self_attn.dense": 2.0,
        "layers.0.mlp.dense_h_to_4h": pytest.approx(0.01),
    }
    assert activation_scales({"a": 448.0}, multiplier=0.5) == {"a": 0.5}
    for value in (0.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="no usable range"):
            activation_scales({"layers.3.mlp.dense_4h_to_h": value})


def test_patch_values_follow_the_runtime_order_and_normalization():
    rng = np.random.default_rng(1)
    picture = rng.integers(0, 256, (4, 6, 3), dtype=np.uint8)
    expected = []
    for row in range(2):
        for column in range(3):
            for y in range(row * 2, row * 2 + 2):
                for x in range(column * 2, column * 2 + 2):
                    for channel in range(3):
                        unit = np.float32(float(picture[y, x, channel]) * (1.0 / 255.0))
                        expected.append((unit - np.float32(0.5)) / np.float32(0.5))
    values = patch_values(picture, 2)
    assert values.shape == (6, 12) and values.dtype == np.float32
    np.testing.assert_array_equal(values.ravel(), np.asarray(expected, dtype=np.float32))


def test_calibration_pictures_are_deterministic_whole_patches():
    first = calibration_picture(5, 3, 4, 30)
    assert first.shape == (90, 120, 3) and first.dtype == np.uint8
    np.testing.assert_array_equal(first, calibration_picture(5, 3, 4, 30))
    assert not np.array_equal(first, calibration_picture(6, 3, 4, 30))


def test_calibration_prompts_use_the_runtime_layout():
    samples = calibration_samples(
        PUBLISHED, lambda text: [500 + len(text)], newline=71019, answer=71122
    )
    assert len(samples) == CALIBRATION_PICTURES
    for index, (ids, patches) in enumerate(samples):
        rows, columns = CALIBRATION_GRIDS[index % len(CALIBRATION_GRIDS)]
        image = rows * (columns + 1)
        grid = ids[:image].reshape(rows, columns + 1)
        assert (grid[:, :columns] == PUBLISHED.image_id).all()
        assert (grid[:, columns] == 71019).all()
        assert ids[image] == PUBLISHED.bos and ids[-1] == 71122 and len(ids) == image + 3
        assert patches.shape == (rows * columns, PUBLISHED.patch_values)
        assert len(ids) + CALIBRATION_NEW_TOKENS <= CALIBRATION_CAPACITY


@pytest.mark.parametrize(("precision", "quantization_name"), [("bf16", "nvfp4"), ("fp16", "fp8")])
def test_build_rejects_unsupported_quantization(tmp_path, precision, quantization_name):
    from families.fuyu.model import build
    from tensorrt_model_connect import BuildRequest

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="fuyu",
        task="images_text_to_text",
        precision=precision,
        quantization=quantization_name,
    )
    with pytest.raises(ValueError, match="quantization none or fp8"):
        build(request, None)


def _run(trt, torch, plan, inputs, outputs):
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    for name, tensor in {**inputs, **outputs}.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return engine


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_projection_tracks_bf16():
    """An FP8 ``Graph.affine`` on an FP32 input builds real FP8 layers and stays close to BF16."""
    import tensorrt as trt
    import torch

    from families.fuyu.graph import FP32, Graph

    rng = np.random.default_rng(3)
    rows, inner, outer = 5, 128, 96
    x = rng.standard_normal((rows, inner)).astype(np.float32)
    prefix = "language_model.model.layers.0.mlp.dense_h_to_4h"
    weights = {
        prefix + ".weight": (rng.standard_normal((outer, inner)) / np.sqrt(inner)).astype(BF16),
        prefix + ".bias": rng.standard_normal(outer).astype(BF16),
    }
    name = "layers.0.mlp.dense_h_to_4h"
    outputs = {}
    for label, quant in (
        ("bf16", None),
        ("fp8", QuantContext({name: float(np.abs(x).max()) / 448})),
    ):
        graph = Graph(quant=quant)
        if quant is not None:
            quant.configure(graph.config)
        source = graph.net.add_input("x", FP32, (rows, inner))
        graph.output(graph.cast(graph.affine(source, weights, prefix)), "y")
        plan = graph.builder.build_serialized_network(graph.net, graph.config)
        assert plan is not None
        result = torch.empty((rows, outer), dtype=torch.float32, device="cuda")
        engine = _run(trt, torch, plan, {"x": torch.from_numpy(x).cuda()}, {"y": result})
        if quant is not None:
            info = engine.create_engine_inspector().get_engine_information(
                trt.LayerInformationFormat.JSON
            )
            assert "FP8" in info or "e4m3" in info, info[:2000]
        outputs[label] = result.reshape(-1)
    assert torch.isfinite(outputs["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(outputs["fp8"], outputs["bf16"], dim=0)
    assert cosine > 0.99, float(cosine)


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_build_time_calibration_observes_every_projection(tmp_path):
    """The calibration engine reports a positive range for every projection; the FP8 decoder builds."""
    import tensorrt as trt

    from families.fuyu.graph import build_engine

    rng = np.random.default_rng(4)
    weights = {}
    for name, shape in expected_shapes(TINY).items():
        if name.endswith("layernorm.weight"):
            weights[name] = np.ones(shape, dtype=BF16)
        else:
            weights[name] = (rng.standard_normal(shape) * 0.2).astype(BF16)
    names = projection_names(TINY)
    observer = quantization.Observer(names)
    plan = build_engine(TINY, weights, CALIBRATION_CAPACITY, observer=observer)
    assert observer.outputs == names
    samples = calibration_samples(TINY, lambda text: [10 + len(text) % 7, 11], newline=4, answer=5)
    runtime = {"capacity": CALIBRATION_CAPACITY, "prefill_rows": 128}
    amax = quantization.run_calibration(plan, TINY, runtime, names, samples)
    assert set(amax) == set(names)
    assert all(np.isfinite(value) and value > 0 for value in amax.values()), amax
    quant = QuantContext(activation_scales(amax))
    fp8 = build_engine(TINY, weights, 64, quant=quant)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(fp8)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info or "e4m3" in info
