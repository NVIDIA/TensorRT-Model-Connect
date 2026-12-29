# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""VIP-LLaVA FP8 projector quantization: weights, scale file, recipe and a tiny engine."""

import json
from pathlib import Path
import sys

import ml_dtypes
import numpy as np
import pytest
import tensorrt as trt

from families.vipllava import calibrate_scales, quantization as q

TABLE = json.loads((Path(q.__file__).parent / q.ACTIVATION_SCALES_FILENAME).read_text())
CFG = dict(hidden_size=1024, num_hidden_layers=24, image_size=336, projection_dim=4096)


def test_fp8_weight_scale_and_round_trip():
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((64, 48)).astype(np.float32)
    packed, scale = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() * 2**-4
    assert q.quantize_fp8_weight(np.zeros((4, 4), np.float32))[1] == q.WEIGHT_SCALE_FLOOR
    with pytest.raises(ValueError, match="nonfinite"):
        q.quantize_fp8_weight(np.full((2, 2), np.inf, np.float32))


def test_committed_scale_file():
    assert len(TABLE) == 1
    ((key, entry),) = TABLE.items()
    assert key.startswith("vipllava-h1024-l24-s336-proj4096-w")
    assert sorted(entry) == sorted(q.PROJECTOR)
    assert all(value > 0 for value in entry.values())


def _weights(total):
    weight = np.zeros((1024, 1024), np.float32)
    weight[0, 0] = total
    return {q.FINGERPRINT: weight}


def test_scale_key_and_recipe():
    key = next(iter(TABLE))
    total = float(key.rsplit("-w", 1)[1])
    weights = _weights(total)
    assert q.scale_key(CFG, weights) == key
    quant = q.fp8_quantization(CFG, weights)
    assert sorted(quant.input_scales) == sorted(q.PROJECTOR)
    assert quant.matmul("vision_model.encoder.layers.0.mlp.fc1") is None
    assert callable(quant.matmul("multi_modal_projector.linear_1"))
    with pytest.raises(NotImplementedError, match="calibrate_scales.py"):
        q.fp8_quantization(CFG, _weights(total + 1))
    with pytest.raises(ValueError, match="no vision_model"):
        q.scale_key(CFG, {})


@pytest.mark.parametrize("bad", [0.0, float("nan"), True, "0.1"])
def test_invalid_scale(bad):
    scales = dict.fromkeys(q.PROJECTOR, 0.1)
    scales["multi_modal_projector.linear_2"] = bad
    with pytest.raises(ValueError, match="finite and positive"):
        q.fp8_quantization(CFG, {}, scales=scales)
    del scales["multi_modal_projector.linear_2"]
    with pytest.raises(ValueError, match="no entry"):
        q.fp8_quantization(CFG, {}, scales=scales)
    assert not q.fp8_quantization(CFG, {}, scales=dict.fromkeys(q.PROJECTOR)).input_scales


def test_calibration_cli(monkeypatch, tmp_path, capsys):
    (tmp_path / "a.jpg").write_bytes(b"")
    seen = {}

    def fake(model_dir, images, out):
        seen.update(images=images, out=out)
        return dict.fromkeys(q.PROJECTOR, 0.1)

    monkeypatch.setattr(calibrate_scales, "calibrate", fake)
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--model-dir", str(tmp_path), "--images", str(tmp_path), "--out", "o.json"],
    )
    calibrate_scales.main()
    assert seen["images"] == [tmp_path / "a.jpg"] and seen["out"] == Path("o.json")
    assert "wrote 2 scales" in capsys.readouterr().out


def test_tiny_fp8_projection_engine():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    rng = np.random.default_rng(3)
    weight = (rng.standard_normal((64, 32)) * 0.1).astype(np.float32)
    x = rng.standard_normal((1, 8, 32)).astype(np.float32)
    name = "multi_modal_projector.linear_1"
    quant = q.QuantContext({name: float(np.abs(x).max()) / 448}, {name + ".weight": weight})
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    source = network.add_input("x", trt.float32, x.shape)
    half = network.add_cast(source, trt.float16).get_output(0)
    out = network.add_cast(quant.matmul(name)(network, half), trt.float32).get_output(0)
    out.name = "y"
    network.mark_output(out)
    settings = builder.create_builder_config()
    quant.configure(settings)
    plan = builder.build_serialized_network(network, settings)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    inspector = engine.create_engine_inspector()
    info = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info or "Fp8" in info or "e4m3" in info
    context = engine.create_execution_context()
    tensors = {"x": torch.from_numpy(x).cuda(), "y": torch.zeros(1, 8, 64, device="cuda")}
    for key, value in tensors.items():
        context.set_tensor_address(key, value.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    expected = x @ weight.T
    actual = tensors["y"].cpu().numpy()
    assert np.isfinite(actual).all()
    assert np.abs(actual - expected).max() < 0.1 * np.abs(expected).max()
