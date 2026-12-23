# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.wav2vec2_conformer import calibrate_fp8_scales as calibration
from families.wav2vec2_conformer import quantization
from families.wav2vec2_conformer.model import build
from tensorrt_model_connect import BuildRequest

COMMITTED = Path(quantization.__file__).with_name(quantization.ACTIVATION_SCALES_FILENAME)
CONFIG = {"hidden_size": 1024, "num_hidden_layers": 24, "vocab_size": 32}


def _head(bias):
    return {"lm_head.bias": np.asarray(bias, dtype=np.float32)}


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
    assert len(names) == 10 * 24 == len(set(names))
    assert names[:10] == [f"layer.0.{stem}" for stem in quantization.STEMS]
    assert names[-1] == "layer.23.ffn2_fc2"


def test_scale_key_tells_checkpoints_apart():
    first = quantization.scale_key(CONFIG, _head([0.1, -0.2, 0.3, 9.0]))
    assert first == "wav2vec2_conformer-h1024-l24-v32-+0.1000_-0.2000_+0.3000"
    assert quantization.scale_key(CONFIG, _head([0.1, -0.2, 0.31])) != first
    assert quantization.scale_key({**CONFIG, "num_hidden_layers": 12}, _head([0.1, -0.2, 0.3])) != first


def test_committed_table_covers_every_projection():
    table = json.loads(COMMITTED.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        layers = int(key.split("-l")[1].split("-")[0])
        names = quantization.projection_names(layers)
        assert set(scales) == set(names), key
        assert quantization.load_activation_scales(key, layers) == {name: scales[name] for name in names}
        # linear_q and linear_k read the same rotated hidden states.
        for layer in range(layers):
            assert scales[f"layer.{layer}.q"] == scales[f"layer.{layer}.k"]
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
    scales["layer.1.pw1"] = value
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({"key": scales}), encoding="utf-8")
    with pytest.raises(ValueError, match="layer.1.pw1"):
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
    assert not context.should_quantize("layer.2.q")
    with pytest.raises(NotImplementedError, match="nvfp4"):
        quantization.quant_context(config, weights, "nvfp4", path)


def test_quantized_checkpoints_are_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "wav2vec2-conformer"}), encoding="utf-8")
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
    request = BuildRequest(tmp_path, tmp_path / "model.bundle", "wav2vec2_conformer", "transcription", "fp32",
                           quantization="fp8")
    with pytest.raises(NotImplementedError, match="fp16"):
        build(request, None)
    with pytest.raises(NotImplementedError, match="nvfp4"):
        build(replace(request, precision="fp16", quantization="nvfp4"), None)


def test_calibration_hooks_map_transformers_modules():
    stem = "wav2vec2_conformer.encoder.layers.7."
    expected = {
        "ffn1.intermediate_dense": "ffn1_fc1", "ffn1.output_dense": "ffn1_fc2",
        "self_attn.linear_q": "q", "self_attn.linear_k": "k", "self_attn.linear_v": "v",
        "self_attn.linear_out": "o", "conv_module.pointwise_conv1": "pw1",
        "conv_module.pointwise_conv2": "pw2", "ffn2.intermediate_dense": "ffn2_fc1",
        "ffn2.output_dense": "ffn2_fc2",
    }
    for module, short in expected.items():
        assert calibration.short_name(stem + module) == f"layer.7.{short}"
    assert sorted(expected.values()) == sorted(quantization.STEMS)
    for module in ("conv_module.depthwise_conv", "ffn1_layer_norm", "self_attn", "ffn1"):
        assert calibration.short_name(stem + module) is None
    assert calibration.short_name("lm_head") is None
    assert calibration.short_name("wav2vec2_conformer.feature_projection.projection") is None


def test_calibration_cli_parses_both_commands(monkeypatch):
    calls = []
    monkeypatch.setattr(calibration, "fetch_clips", lambda *args: calls.append(("fetch", args)))
    monkeypatch.setattr(calibration, "calibrate", lambda *args: calls.append(("calibrate", args)))
    calibration.main(["fetch", "--out", "clips"])
    calibration.main(["calibrate", "--model-dir", "model", "--clips", "clips"])
    assert calls == [("fetch", (Path("clips"), 96)), ("calibrate", (Path("model"), Path("clips")))]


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


def test_tiny_fp8_conformer_tracks_transformers():
    """A tiny FP8 engine with scales measured on its own inputs stays near the fp32 model."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    import tensorrt as trt
    from transformers import Wav2Vec2ConformerConfig, Wav2Vec2ConformerForCTC, Wav2Vec2FeatureExtractor

    from families.wav2vec2_conformer.model import compile_engine, required_shapes

    torch.manual_seed(2041)
    config = Wav2Vec2ConformerConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, conv_dim=(32, 32), conv_kernel=(5, 3), conv_stride=(2, 2), conv_bias=True,
        conv_depthwise_kernel_size=3, vocab_size=16, feat_extract_norm="layer", position_embeddings_type="rotary",
        hidden_act="swish", max_source_positions=64, mask_time_prob=0.0)
    reference = Wav2Vec2ConformerForCTC(config).cuda().eval()
    processor = Wav2Vec2FeatureExtractor(do_normalize=True, sampling_rate=16000)
    audio = np.random.default_rng(5).normal(0.0, 0.3, 200).astype(np.float32)
    values = processor(audio, sampling_rate=16000, return_tensors="pt").input_values.cuda()
    amax = {}
    for name, module in reference.named_modules():
        short = calibration.short_name(name)
        if short is not None:
            module.register_forward_pre_hook(
                lambda _m, inputs, short=short: amax.__setitem__(short, float(inputs[0].abs().max())))
    with torch.inference_mode():
        expected = reference(values).logits[0]
    assert set(amax) == set(quantization.projection_names(2))
    context = quantization.QuantContext({name: value / 448 for name, value in amax.items()})
    weights = {name: value.float().cpu().numpy() for name, value in reference.state_dict().items()
               if name in required_shapes(config.to_dict())}
    plan = compile_engine(config.to_dict(), weights, 64, precision="fp16", quant=context)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    execution = engine.create_execution_context()
    raw = torch.from_numpy(audio).cuda()
    assert execution.set_input_shape("input_values", tuple(raw.shape))
    output = torch.empty(tuple(execution.get_tensor_shape("logits")), device="cuda")
    execution.set_tensor_address("input_values", raw.data_ptr())
    execution.set_tensor_address("logits", output.data_ptr())
    assert execution.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert output.shape == expected.shape and torch.isfinite(output).all()
    cosine = torch.nn.functional.cosine_similarity(output.flatten(), expected.flatten(), dim=0)
    assert float(cosine) > 0.99
