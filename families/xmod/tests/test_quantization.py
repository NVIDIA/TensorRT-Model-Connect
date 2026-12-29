# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization: weight scales, scale table contract, calibration helpers, engine."""

from dataclasses import replace
import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.xmod import calibrate_fp8_scales as calibration
from families.xmod import quantization
from families.xmod.model import build, compile_engine
from tools.variant_coverage import covers_variant


def tiny_checkpoint():
    torch = pytest.importorskip("torch")
    from transformers import XmodConfig, XmodModel

    torch.manual_seed(7)
    config = XmodConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=2,
        intermediate_size=64,
        vocab_size=64,
        max_position_embeddings=16,
        languages=["de_DE", "en_XX"],
        pre_norm=False,
        adapter_layer_norm=False,
        adapter_reuse_layer_norm=True,
        ln_before_adapter=True,
    )
    model = XmodModel(config, add_pooling_layer=False).eval()
    weights = {"roberta." + name: tensor.numpy() for name, tensor in model.state_dict().items()}
    return weights, config.to_dict()


@pytest.fixture
def tiny(monkeypatch):
    weights, config = tiny_checkpoint()
    names = quantization.module_names(config["num_hidden_layers"])
    table = {quantization.scale_key(config, weights): {name: 0.05 for name in names}}
    monkeypatch.setattr(
        quantization, "load_activation_scales", lambda cfg, w: table[quantization.scale_key(cfg, w)]
    )
    return weights, config, table


def test_weight_scale_is_amax_over_448_and_round_trips():
    weight = np.linspace(-3.0, 2.0, 64, dtype=np.float32).reshape(8, 8)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert scale == pytest.approx(3.0 / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 of each value.
    assert np.all(np.abs(restored - weight) <= np.abs(weight) * 2**-4 + 1e-6)


def test_zero_weight_has_no_scale():
    with pytest.raises(ValueError, match="amax"):
        quantization.quantize_fp8_weight(np.zeros((4, 4), np.float32))


def test_every_projection_gets_fp8_weight_and_input_scale(tiny):
    weights, config, _ = tiny
    context = quantization.build_quant_context(config, weights, "fp8")
    assert set(context.scales) == set(quantization.module_names(2))
    assert len(context.scales) == 14
    adapter = weights["roberta.encoder.layer.1.output.adapter_modules.en_XX.dense1.weight"]
    item = context.scales["layer.1.output.adapter_modules.en_XX.dense1"]
    assert item.input_scale == 0.05
    assert item.weight.packed.shape == adapter.T.shape
    assert item.weight.weight_scale == pytest.approx(np.abs(adapter).max() / 448.0)
    assert context.should_quantize("layer.0.attention.self.value")
    assert not context.should_quantize("layer.0.attention.output.dense")


def test_null_scale_keeps_projection_fp16(tiny):
    weights, config, table = tiny
    entry = next(iter(table.values()))
    entry["layer.0.output.dense"] = None
    context = quantization.build_quant_context(config, weights, "fp8")
    assert not context.should_quantize("layer.0.output.dense")
    assert context.should_quantize("layer.1.output.dense")


def test_missing_or_extra_scale_is_an_error(tiny):
    weights, config, table = tiny
    entry = next(iter(table.values()))
    entry["layer.5.output.dense"] = 0.1
    with pytest.raises(ValueError, match="not quantized"):
        quantization.build_quant_context(config, weights, "fp8")
    del entry["layer.5.output.dense"]
    del entry["layer.1.output.adapter_modules.en_XX.dense2"]
    with pytest.raises(ValueError, match="no activation scale"):
        quantization.build_quant_context(config, weights, "fp8")


def test_bad_scale_values_are_refused(tiny):
    weights, config, table = tiny
    entry = next(iter(table.values()))
    entry["layer.0.output.dense"] = 1e-6
    with pytest.raises(ValueError, match="smallest normal fp16"):
        quantization.build_quant_context(config, weights, "fp8")
    entry["layer.0.output.dense"] = float("nan")
    with pytest.raises(ValueError, match="finite and positive"):
        quantization.build_quant_context(config, weights, "fp8")


def test_quantized_checkpoint_and_other_schemes_are_refused(tiny):
    weights, config, _ = tiny
    with pytest.raises(ValueError, match="already quantized"):
        quantization.build_quant_context(
            config, {**weights, "x.weight_scale": np.ones(1, np.float32)}, "fp8"
        )
    with pytest.raises(ValueError, match="already quantized"):
        quantization.build_quant_context(
            {**config, "quantization_config": {"q": 1}}, weights, "fp8"
        )
    with pytest.raises(NotImplementedError, match="supports quantization"):
        quantization.build_quant_context(config, weights, "nvfp4")


def test_build_refuses_other_schemes_and_fp32_before_weights(tmp_path):
    request = BuildRequest(
        tmp_path, tmp_path / "out.bundle", "xmod", "encoding", "fp16", quantization="nvfp4"
    )
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        build(request, None)
    with pytest.raises(ValueError, match="needs precision fp16"):
        build(replace(request, precision="fp32", quantization="fp8"), None)


def test_unknown_checkpoint_asks_for_calibration():
    weights, config = tiny_checkpoint()
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        quantization.load_activation_scales(config, weights)


def test_committed_table_covers_every_projection():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, entry in table.items():
        layers = int(key.split("-l")[1].split("-")[0])
        assert set(entry) == set(quantization.module_names(layers))
        assert all(value is None or (np.isfinite(value) and value > 0) for value in entry.values())
        for layer in range(layers):
            # Query, key and value read one input and share its Quantize.
            assert (
                len(
                    {
                        entry[f"layer.{layer}.attention.self.{name}"]
                        for name in ("query", "key", "value")
                    }
                )
                == 1
            )


def test_calibration_helpers():
    assert (
        calibration.projection_name("encoder.layer.3.attention.self.key")
        == "layer.3.attention.self.key"
    )
    assert (
        calibration.projection_name("encoder.layer.3.output.adapter_modules.en_XX.dense2")
        == "layer.3.output.adapter_modules.en_XX.dense2"
    )
    assert calibration.projection_name("encoder.layer.3.attention.output.dense") is None
    assert (
        calibration.projection_name("encoder.layer.3.output.adapter_modules.de_DE.dense1") is None
    )
    table, excluded = calibration.split_outlier_scales(
        {f"layer.{i}.output.dense": 1.0 for i in range(4)} | {"layer.4.output.dense": 30.0}
    )
    assert excluded == ["layer.4.output.dense"] and table["layer.4.output.dense"] is None
    lengths = calibration.calibration_lengths(5, 2)
    assert lengths[-2:] == [510, 510] and all(8 <= n <= 126 for n in lengths[:5])
    assert calibration.passages([[1, 2, 3], [4, 5]], [2, 2, 2]) == [[1, 2], [3, 4]]


def run_plan(plan, ids, mask, width=32):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    length = len(ids)
    ids = torch.tensor(ids, dtype=torch.int32, device="cuda")
    positions = (ids != 1).int().cumsum(0).int() * (ids != 1).int() + 1
    buffers = {
        "input_ids": ids,
        "position_ids": positions,
        "attention_mask": torch.tensor(mask, dtype=torch.float32, device="cuda"),
        "hidden_states": torch.empty(length, width, device="cuda"),
    }
    for name, value in buffers.items():
        assert context.set_tensor_address(name, value.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return buffers["hidden_states"].cpu().numpy()


@pytest.mark.gpu
@covers_variant(precision="fp16", quantization="fp8")
def test_fp8_engine_runs_close_to_fp16(tiny):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    weights, config, _ = tiny
    ids, mask = [0, 7, 3, 12, 2, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0, 0]
    half = run_plan(compile_engine(config, weights, 8, precision="fp16"), ids, mask)[:5]
    context = quantization.build_quant_context(config, weights, "fp8")
    plan = compile_engine(config, weights, 8, precision="fp16", quant_ctx=context)
    fp8 = run_plan(plan, ids, mask)[:5]
    assert np.isfinite(fp8).all()
    cosine = (half * fp8).sum(-1) / (np.linalg.norm(half, axis=-1) * np.linalg.norm(fp8, axis=-1))
    assert cosine.min() > 0.98


def test_fp8_needs_fp16(tiny):
    weights, config, _ = tiny
    context = quantization.build_quant_context(config, weights, "fp8")
    with pytest.raises(ValueError, match="needs precision fp16"):
        compile_engine(config, weights, 8, precision="fp32", quant_ctx=context)
