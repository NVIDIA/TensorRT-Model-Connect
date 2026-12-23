# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.vivit import calibrate_fp8_scales as calibration
from families.vivit import quantization
from families.vivit.model import build
from tensorrt_model_connect import BuildRequest

COMMITTED = Path(quantization.__file__).with_name(quantization.ACTIVATION_SCALES_FILENAME)
CONFIG = {"hidden_size": 768, "num_hidden_layers": 12}


def _head(bias):
    return {"classifier.bias": np.asarray(bias, dtype=np.float32)}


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


def test_projection_names_leave_the_attention_output_unquantized():
    names = quantization.projection_names(12)
    assert len(names) == 5 * 12 == len(set(names))
    assert names[:5] == [f"layer.0.{stem}" for stem in ("q", "k", "v", "fc1", "fc2")]
    assert not any(name.endswith(".o") for name in names)


def test_scale_key_tells_checkpoints_apart():
    first = quantization.scale_key(CONFIG, _head([0.1, -0.2, 0.3, 9.0]))
    assert first == "vivit-h768-l12-+0.1000_-0.2000_+0.3000"
    assert quantization.scale_key(CONFIG, _head([0.1, -0.2, 0.31])) != first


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
        quantization.quant_context(CONFIG, _head([5.0, 5.0, 5.0]), "fp8")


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
    config = {**CONFIG, "num_hidden_layers": 2}
    weights = _head([1.0, 2.0, 3.0])
    scales = {name: 0.01 for name in quantization.projection_names(2)}
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({quantization.scale_key(config, weights): scales}), encoding="utf-8")
    context = quantization.quant_context(config, weights, "fp8", path)
    assert all(context.should_quantize(name) for name in quantization.projection_names(2))
    assert not context.should_quantize(None)
    assert not context.should_quantize("layer.0.o")
    with pytest.raises(NotImplementedError, match="nvfp4"):
        quantization.quant_context(config, weights, "nvfp4", path)


def test_quantized_checkpoints_are_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "vivit"}), encoding="utf-8")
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


def test_fp8_needs_the_fp16_graph(tmp_path):
    request = BuildRequest(
        tmp_path,
        tmp_path / "test.bundle",
        "vivit",
        "video_classification",
        "fp32",
        quantization="fp8",
    )
    with pytest.raises(NotImplementedError, match="fp16"):
        build(request, None)
    with pytest.raises(NotImplementedError, match="nvfp4"):
        build(replace(request, precision="fp16", quantization="nvfp4"), None)


def test_calibration_hooks_map_transformers_modules():
    stem = "vivit.encoder.layer.7."
    assert calibration.short_name(stem + "attention.attention.query") == "layer.7.q"
    assert calibration.short_name(stem + "attention.attention.key") == "layer.7.k"
    assert calibration.short_name(stem + "attention.attention.value") == "layer.7.v"
    assert calibration.short_name(stem + "intermediate.dense") == "layer.7.fc1"
    assert calibration.short_name(stem + "output.dense") == "layer.7.fc2"
    for module in ("attention.output.dense", "layernorm_before", "attention"):
        assert calibration.short_name(stem + module) is None
    assert calibration.short_name("classifier") is None


def test_calibration_frame_sampling():
    assert calibration.sample_frames(list(range(100))) == list(range(18, 82, 2))
    assert calibration.sample_frames(list(range(40))) == list(range(4, 36))
    short = calibration.sample_frames(list(range(10)))
    assert len(short) == 32 and short[:3] == [9, 9, 8]
    with pytest.raises(ValueError, match="no frames"):
        calibration.sample_frames([])


def test_calibration_cli_parses_the_command(monkeypatch):
    calls = []
    monkeypatch.setattr(calibration, "calibrate", lambda *args: calls.append(args))
    calibration.main(["calibrate", "--model-dir", "model", "--videos", "train"])
    assert calls == [(Path("model"), Path("train"), 128)]


def test_tiny_fp8_vivit_tracks_transformers():
    """A tiny FP8 engine with scales measured on its own inputs stays near the fp32 model."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    import tensorrt as trt
    from transformers import VivitConfig, VivitForVideoClassification

    from families.vivit.model import compile_engine

    torch.manual_seed(91)
    config = VivitConfig(
        image_size=32,
        num_frames=4,
        tubelet_size=[2, 8, 8],
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_labels=16,
    )
    config._attn_implementation = "eager"
    reference = VivitForVideoClassification(config).cuda().eval()
    pixels = torch.rand(1, 4, 3, 32, 32, device="cuda") * 2 - 1
    amax = {}
    for name, module in reference.named_modules():
        short = calibration.short_name(name)
        if short is not None:
            module.register_forward_pre_hook(
                lambda _m, inputs, short=short: amax.__setitem__(
                    short, float(inputs[0].abs().max())
                )
            )
    with torch.inference_mode():
        expected = reference(pixels).logits
    assert set(amax) == set(quantization.projection_names(2))
    context = quantization.QuantContext({name: value / 448 for name, value in amax.items()})
    weights = {k: v.detach().cpu().numpy().copy() for k, v in reference.state_dict().items()}
    plan = compile_engine(config.to_dict(), weights, precision="fp16", quant=context)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info.upper() or "E4M3" in info.upper()
    execution = engine.create_execution_context()
    source = pixels.permute(0, 2, 1, 3, 4).contiguous()
    output = torch.empty(tuple(engine.get_tensor_shape("logits")), device="cuda")
    execution.set_tensor_address("pixel_values", source.data_ptr())
    execution.set_tensor_address("logits", output.data_ptr())
    assert execution.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert torch.isfinite(output).all()
    cosine = torch.nn.functional.cosine_similarity(output.flatten(), expected.flatten(), dim=0)
    assert float(cosine) > 0.99
