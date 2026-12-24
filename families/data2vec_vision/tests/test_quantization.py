# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data2Vec Vision FP8 self-quantization: weight scales, scale table, refusals, tool and a tiny engine."""

import json
import math
from dataclasses import replace
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.data2vec_vision import calibrate_fp8_scales, quantization
from families.data2vec_vision.config import relative_position_index
from families.data2vec_vision.model import build
from tensorrt_model_connect import BuildRequest
from tools.variant_coverage import covers_variant

_CFG = {
    "hidden_size": 32,
    "num_attention_heads": 2,
    "num_hidden_layers": 2,
    "intermediate_size": 64,
    "patch_size": 16,
    "image_size": 32,
    "grid": 2,
    "layer_norm_eps": 1e-12,
    "use_absolute_position_embeddings": False,
    "use_shared_relative_position_bias": False,
    "use_relative_position_bias": True,
    "layer_scale_init_value": 0.1,
}


def _random_weights(seed=0):
    rng = np.random.default_rng(seed)
    width, inner, grid = _CFG["hidden_size"], _CFG["intermediate_size"], _CFG["grid"]

    def normal(*shape, scale=0.2):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    weights = {
        "embeddings.cls_token": normal(1, 1, width),
        "embeddings.patch_embeddings.projection.weight": normal(width, 3, 16, 16, scale=0.02),
        "embeddings.patch_embeddings.projection.bias": normal(width),
        "layernorm.weight": 1 + normal(width),
        "layernorm.bias": normal(width),
    }
    for layer in range(_CFG["num_hidden_layers"]):
        prefix = f"encoder.layer.{layer}"
        for norm in ("layernorm_before", "layernorm_after"):
            weights[f"{prefix}.{norm}.weight"] = 1 + normal(width)
            weights[f"{prefix}.{norm}.bias"] = normal(width)
        for name in ("query", "key", "value"):
            weights[f"{prefix}.attention.attention.{name}.weight"] = normal(width, width)
            if name != "key":
                weights[f"{prefix}.attention.attention.{name}.bias"] = normal(width)
        for name, shape in (
            ("attention.output.dense", (width, width)),
            ("intermediate.dense", (inner, width)),
            ("output.dense", (width, inner)),
        ):
            weights[f"{prefix}.{name}.weight"] = normal(*shape)
            weights[f"{prefix}.{name}.bias"] = normal(shape[0])
        weights[f"{prefix}.lambda_1"] = normal(width)
        weights[f"{prefix}.lambda_2"] = normal(width)
        table = f"{prefix}.attention.attention.relative_position_bias.relative_position_bias_table"
        weights[table] = normal((2 * grid - 1) ** 2 + 3, _CFG["num_attention_heads"])
    return weights


def _table(weights, value=0.02):
    return {
        quantization.scale_key(_CFG, weights): dict.fromkeys(quantization.projections(_CFG), value)
    }


def test_weight_scale_round_trip():
    weight = np.random.default_rng(1).standard_normal((16, 32)).astype(np.float32)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() * 2**-4 + 1e-6


def test_zero_weight_is_rejected():
    with pytest.raises(ValueError, match="amax"):
        quantization.quantize_fp8_weight(np.zeros((4, 4), dtype=np.float32))


def test_every_encoder_projection_is_quantized():
    names = quantization.projections(_CFG)
    assert len(names) == _CFG["num_hidden_layers"] * 6 == len(set(names))
    assert "encoder.layer.1.attention.output.dense" in names
    assert not any("embeddings" in name or name.startswith("layernorm") for name in names)


def test_committed_table_covers_every_projection():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table, "the committed scale table is empty"
    names = [
        f"encoder.layer.{layer}.{stem}"
        for layer in range(12)
        for stem in quantization.LAYER_PROJECTIONS
    ]
    for key, scales in table.items():
        assert key.startswith("data2vec_vision-h768-l12-i3072-p16-s224-w")
        assert sorted(scales) == sorted(names)
        assert all(math.isfinite(value) and value > 0 for value in scales.values())
        # q, k and v read the same layer-norm output, so they share one scale.
        for layer in range(12):
            prefix = f"encoder.layer.{layer}.attention.attention"
            assert scales[f"{prefix}.query"] == scales[f"{prefix}.key"] == scales[f"{prefix}.value"]
        # No projection is an outlier of its kind (the recipe would leave it unquantized).
        for stem in quantization.LAYER_PROJECTIONS:
            values = [scales[f"encoder.layer.{layer}.{stem}"] for layer in range(12)]
            assert max(values) < 20 * float(np.median(values)), stem


def test_scale_key_tells_checkpoints_apart():
    weights = _random_weights()
    other = dict(weights, **{"embeddings.cls_token": weights["embeddings.cls_token"] * 2})
    assert quantization.scale_key(_CFG, weights).startswith("data2vec_vision-h32-l2-i64-p16-s32-w")
    assert quantization.scale_key(_CFG, weights) != quantization.scale_key(_CFG, other)


def test_unknown_checkpoint_names_the_calibration_tool():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.quantize(_CFG, _random_weights(), "fp8")


@pytest.mark.parametrize("change", ["drop", "extra", "zero", "nan", "string"])
def test_invalid_tables_are_rejected(monkeypatch, change):
    weights = _random_weights()
    table = _table(weights)
    scales = next(iter(table.values()))
    name = "encoder.layer.0.output.dense"
    if change == "drop":
        del scales[name]
    elif change == "extra":
        scales["encoder.layer.0.attention.relative_position_bias"] = 0.02
    else:
        scales[name] = {"zero": 0.0, "nan": float("nan"), "string": "0.02"}[change]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: table[key])
    with pytest.raises(ValueError, match="scale"):
        quantization.quantize(_CFG, weights, "fp8")


def test_only_fp8_is_supported():
    with pytest.raises(NotImplementedError, match="fp8"):
        quantization.quantize(_CFG, _random_weights(), "nvfp4")


def test_quantized_checkpoint_is_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant": "fp8"}}))
    with pytest.raises(ValueError, match="already quantized"):
        quantization.check_not_quantized(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    quantization.check_not_quantized(tmp_path)


def test_fp8_on_the_fp32_graph_fails_before_opening_the_checkpoint(tmp_path):
    request = BuildRequest(
        tmp_path / "missing",
        tmp_path / "model.bundle",
        "data2vec_vision",
        "image_to_token_features",
        "fp32",
        quantization="fp8",
    )
    with pytest.raises(NotImplementedError, match="requires precision=fp16"):
        build(request, None)
    with pytest.raises(NotImplementedError, match="nvfp4"):
        build(replace(request, precision="fp16", quantization="nvfp4"), None)


def test_calibration_records_the_largest_input():
    torch = pytest.importorskip("torch")

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Linear(3, 2)
            self.device = torch.device("cpu")

        def forward(self, pixel_values):
            return self.first(pixel_values)

    def processor(images, return_tensors):
        return {"pixel_values": torch.tensor(images, dtype=torch.float32)}

    amax = calibrate_fp8_scales.collect_amax(
        _Model(), processor, [[1.0, -5.0, 2.0], [0.5, 0.5, 3.0]], ["first"]
    )
    assert amax == {"first": 5.0}


def test_calibration_images_and_cli(tmp_path, monkeypatch):
    from PIL import Image

    for index, label in enumerate((7, 999)):
        Image.new("L", (8, 8), 255).save(tmp_path / f"img_{index:04d}.jpg")
        (tmp_path / f"img_{index:04d}.cls").write_text(str(label))
    pictures, labels = calibrate_fp8_scales.load_images(tmp_path, 0, 5)
    assert labels == [7, 999] and pictures[0].mode == "RGB"

    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch", lambda *args: calls.append(("fetch", *args)))
    monkeypatch.setattr(
        calibrate_fp8_scales, "calibrate", lambda *args: calls.append(("calibrate", *args))
    )
    calibrate_fp8_scales.main(["fetch", "--out", str(tmp_path), "--count", "4"])
    calibrate_fp8_scales.main(
        ["calibrate", "--model-dir", str(tmp_path), "--images", str(tmp_path)]
    )
    assert calls == [("fetch", tmp_path, 4), ("calibrate", tmp_path, tmp_path, 256)]


def _run(plan, pixels):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    source = torch.from_numpy(pixels).cuda()
    output = torch.empty(tuple(engine.get_tensor_shape("last_hidden_state")), device="cuda")
    context.set_tensor_address("pixel_values", source.data_ptr())
    context.set_tensor_address("last_hidden_state", output.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return output.cpu().numpy()


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16", quantization="fp8")
def test_tiny_fp8_engine_tracks_the_fp32_engine(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    import tensorrt as trt

    from families.data2vec_vision.model import build_engine

    assert relative_position_index(_CFG["grid"]).shape == (5, 5)
    weights = _random_weights()
    table = _table(weights)
    pixels = np.random.default_rng(1).standard_normal((1, 3, 32, 32)).astype(np.float32)
    reference = _run(build_engine(weights, _CFG), pixels)
    # Calibrate the tiny model on its own input: the largest input of each projection is
    # read from an unquantized fp16 engine is not exposed, so use a uniform generous scale.
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: table[key])
    for name in table[quantization.scale_key(_CFG, weights)]:
        table[quantization.scale_key(_CFG, weights)][name] = 8.0 / 448
    context = quantization.quantize(_CFG, weights, "fp8")
    plan = build_engine(weights, _CFG, precision="fp16", quant=context)
    features = _run(plan, pixels)
    assert np.isfinite(features).all()
    cosine = float(
        (features * reference).sum() / (np.linalg.norm(features) * np.linalg.norm(reference))
    )
    assert cosine > 0.99, cosine

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "fp8" in info.lower() or "e4m3" in info.lower()
