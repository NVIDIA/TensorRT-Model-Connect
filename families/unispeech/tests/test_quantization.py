# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UniSpeech FP8 self-quantization: weight scales, scale table, refusals, tool, GPU checks."""

import json
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from families.unispeech import calibrate_fp8_scales as calibration
from families.unispeech import quantization
from families.unispeech.model import build
from tools.variant_coverage import covers_variant

COMMITTED = Path(quantization.__file__).with_name(quantization.ACTIVATION_SCALES_FILENAME)


def _norm(bias):
    return {"unispeech.encoder.layer_norm.bias": np.asarray(bias, dtype=np.float32)}


def _request(**changes):
    values = {
        "task": "audio_features",
        "backend": "trt",
        "precision": "fp16",
        "quantization": "fp8",
        "dynamic_kv_cache": False,
        "max_batch_size": 1,
        "tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "fp32_layers": None,
        "max_sequence_length": None,
        "image_height": None,
        "image_width": None,
        "video_num_frames": None,
        "mtp_seq_len": None,
        "model_dir": Path("missing"),
        "verbose": False,
    }
    return SimpleNamespace(**{**values, **changes})


def test_weight_scale_is_amax_over_448_and_round_trips():
    weight = np.array([[0.5, -1.75], [0.003, 0.0]], dtype=np.float32)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert scale == pytest.approx(1.75 / 448)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    np.testing.assert_allclose(restored, weight, rtol=0.07, atol=scale)


def test_all_zero_weight_is_refused():
    with pytest.raises(ValueError, match="amax"):
        quantization.quantize_fp8_weight(np.zeros((2, 2), dtype=np.float32))


def test_projection_names_cover_every_encoder_layer():
    names = quantization.projection_names(24)
    assert len(names) == 6 * 24 == len(set(names))
    assert names[:6] == [f"layer.0.{stem}" for stem in quantization.STEMS]
    assert names[-1] == "layer.23.fc2"


def test_scale_key_tells_checkpoints_apart():
    first = quantization.scale_key(_norm([0.1, -0.2, 0.3, 9.0]))
    assert first == "unispeech-h1024-l24-+0.1000_-0.2000_+0.3000"
    assert quantization.scale_key(_norm([0.1, -0.2, 0.31])) != first
    assert quantization.scale_key(_norm([0.1, -0.2, 0.3]), layers=12) != first


def test_committed_table_covers_every_projection():
    table = json.loads(COMMITTED.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        layers = int(key.split("-l")[1].split("-")[0])
        names = quantization.projection_names(layers)
        assert set(scales) == set(names), key
        assert quantization.load_activation_scales(key, layers) == {
            name: scales[name] for name in names
        }
        # q, k and v read the same normalized hidden states.
        for layer in range(layers):
            assert (
                scales[f"layer.{layer}.q"]
                == scales[f"layer.{layer}.k"]
                == scales[f"layer.{layer}.v"]
            )
        # No projection is an outlier of its kind (the recipe would leave it unquantized).
        for stem in quantization.STEMS:
            values = [scales[f"layer.{layer}.{stem}"] for layer in range(layers)]
            assert max(values) < 20 * float(np.median(values)), stem


def test_unknown_checkpoint_points_to_the_calibration_tool():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.quant_context(_norm([5.0, 5.0, 5.0]), "fp8")


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), True, None])
def test_invalid_scales_are_refused(tmp_path, value):
    scales = {name: 0.01 for name in quantization.projection_names(2)}
    scales["layer.1.fc1"] = value
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({"key": scales}), encoding="utf-8")
    with pytest.raises(ValueError, match="layer.1.fc1"):
        quantization.load_activation_scales("key", 2, path)


def test_partial_table_is_refused(tmp_path):
    scales = {name: 0.01 for name in quantization.projection_names(2)[1:]}
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({"key": scales}), encoding="utf-8")
    with pytest.raises(ValueError, match="misses"):
        quantization.load_activation_scales("key", 2, path)


def test_context_quantizes_every_projection_and_nothing_else(tmp_path):
    weights = _norm([1.0, 2.0, 3.0])
    scales = {name: 0.01 for name in quantization.projection_names(2)}
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({quantization.scale_key(weights, 2): scales}), encoding="utf-8")
    context = quantization.quant_context(weights, "fp8", 2, path)
    assert all(context.should_quantize(name) for name in quantization.projection_names(2))
    assert not context.should_quantize(None)
    assert not context.should_quantize("layer.2.q")
    with pytest.raises(NotImplementedError, match="nvfp4"):
        quantization.quant_context(weights, "nvfp4", 2, path)


def test_quantized_checkpoints_are_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "unispeech"}), encoding="utf-8")
    quantization.refuse_quantized_checkpoint(tmp_path)
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "fp8"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="already quantized"):
        quantization.refuse_quantized_checkpoint(tmp_path)
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "hf_quant_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="already quantized"):
        quantization.refuse_quantized_checkpoint(tmp_path)


def test_fp8_needs_the_fp16_graph():
    with pytest.raises(NotImplementedError, match="fp16"):
        build(_request(precision="fp32"), None)
    with pytest.raises(NotImplementedError, match="nvfp4"):
        build(_request(quantization="nvfp4"), None)


def test_calibration_hooks_map_transformers_modules():
    stem = "unispeech.encoder.layers.7."
    expected = {
        "attention.q_proj": "q",
        "attention.k_proj": "k",
        "attention.v_proj": "v",
        "attention.out_proj": "o",
        "feed_forward.intermediate_dense": "fc1",
        "feed_forward.output_dense": "fc2",
    }
    for module, short in expected.items():
        assert calibration.short_name(stem + module) == f"layer.7.{short}"
    assert sorted(expected.values()) == sorted(quantization.STEMS)
    for module in ("attention", "layer_norm", "feed_forward", "final_layer_norm"):
        assert calibration.short_name(stem + module) is None
    assert calibration.short_name("unispeech.feature_projection.projection") is None
    assert calibration.short_name("project_hid") is None


def test_calibration_windows_cover_the_engine_input():
    samples = np.arange(100)
    assert [len(window) for window in calibration.windows(samples, 30)] == [30, 30, 30]
    assert [window[0] for window in calibration.windows(samples, 20)] == [0, 20, 40, 60]
    assert [len(window) for window in calibration.windows(samples[:10], 30)] == [10]


def test_calibration_cli_parses_both_commands(monkeypatch):
    calls = []
    monkeypatch.setattr(calibration, "fetch_clips", lambda *args: calls.append(("fetch", args)))
    monkeypatch.setattr(calibration, "calibrate", lambda *args: calls.append(("calibrate", args)))
    calibration.main(["fetch", "--out", "clips"])
    calibration.main(["calibrate", "--model-dir", "model", "--clips", "clips"])
    assert calls == [("fetch", (Path("clips"), 96)), ("calibrate", (Path("model"), Path("clips")))]


@pytest.mark.gpu
@covers_variant(precision="fp16", quantization="fp8")
def test_one_fp8_projection_on_the_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    import tensorrt as trt

    rng = np.random.default_rng(0)
    activation = rng.standard_normal((40, 64)).astype(np.float16)
    weight = rng.standard_normal((32, 64)).astype(np.float32) * 0.1
    context = quantization.QuantContext({"layer.0.q": float(np.abs(activation).max()) / 448})
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    source = network.add_input("x", trt.float16, activation.shape)
    output = context.matmul(network, source, weight, "layer.0.q")
    output.name = "y"
    network.mark_output(output)
    options = builder.create_builder_config()
    context.configure(options)
    plan = builder.build_serialized_network(network, options)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info.upper() or "E4M3" in info.upper()
    execution = engine.create_execution_context()
    x = torch.from_numpy(activation).cuda()
    y = torch.empty((40, 32), dtype=torch.float16, device="cuda")
    execution.set_tensor_address("x", x.data_ptr())
    execution.set_tensor_address("y", y.data_ptr())
    stream = torch.cuda.current_stream()
    execution.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    expected = activation.astype(np.float32) @ weight.T
    actual = y.float().cpu().numpy()
    cosine = (actual * expected).sum() / np.linalg.norm(actual) / np.linalg.norm(expected)
    assert cosine > 0.999
