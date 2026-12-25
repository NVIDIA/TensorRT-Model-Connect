# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the decoder projections: scales, tables, refusals and one GPU projection."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect.build import BuildRequest

from families.lighton_ocr import calibrate_fp8_scales as calibration
from families.lighton_ocr import model, quantization
from families.lighton_ocr.config import Config

COMMITTED = Path(quantization.__file__).with_name(quantization.ACTIVATION_SCALES_FILENAME)


def _config(**text):
    raw = json.loads((Path(__file__).parent / "data/checkpoint-config.json").read_text())
    raw["text_config"].update(text)
    if "num_hidden_layers" in text:
        raw["text_config"]["layer_types"] = ["full_attention"] * text["num_hidden_layers"]
    return Config.from_dict(raw)


def _table(tmp_path, config, scales):
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({quantization.scale_key(config): scales}), encoding="utf-8")
    return path


def test_weight_scale_is_amax_over_448_and_round_trips():
    torch = pytest.importorskip("torch")
    weight = np.array([[0.5, -1.75], [0.003, 0.0]], dtype=np.float32)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert scale == pytest.approx(1.75 / 448)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = torch.from_numpy(packed).view(torch.float8_e4m3fn).float().numpy() * scale
    np.testing.assert_allclose(restored, weight, rtol=0.07, atol=scale)
    assert restored[0, 1] == pytest.approx(-1.75)


def test_all_zero_weight_is_refused():
    with pytest.raises(ValueError, match="amax"):
        quantization.quantize_fp8_weight(np.zeros((2, 2), dtype=np.float32))


def test_projection_names_cover_the_decoder_without_its_edge_layers():
    config = _config()
    names = quantization.projection_names(config)
    assert len(names) == 7 * (28 - 4)
    assert names[-1] == "layers.25.mlp.down_proj"
    assert names[:7] == [f"layers.2.{stem}" for stem in (
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
    assert quantization.scale_key(config) == "lighton_ocr-h1024-l28-i3072-v151936"


def test_committed_table_covers_the_checkpoint_config():
    config = _config()
    table = json.loads(COMMITTED.read_text(encoding="utf-8"))
    assert list(table) == [quantization.scale_key(config)]
    raw = table[quantization.scale_key(config)]
    assert list(raw) == quantization.projection_names(config)
    # The outlier projection of layer 2 stays in BF16; every other projection is quantized.
    assert [name for name, value in raw.items() if value is None] == ["layers.2.mlp.down_proj"]
    assert calibration.drop_outliers({name: value for name, value in raw.items() if value is not None}) == {
        name: value for name, value in raw.items() if value is not None}
    scales = quantization.load_activation_scales(config)
    assert set(scales) == set(quantization.projection_names(config)) - {"layers.2.mlp.down_proj"}
    for layer in range(2, 26):
        prefix = f"layers.{layer}."
        # q, k and v read the same hidden states and share one calibrated scale, as do gate and up.
        assert scales[prefix + "self_attn.q_proj"] == scales[prefix + "self_attn.k_proj"] == \
            scales[prefix + "self_attn.v_proj"]
        assert scales[prefix + "mlp.gate_proj"] == scales[prefix + "mlp.up_proj"]


def test_outliers_above_twenty_times_the_median_of_their_kind_stay_unquantized():
    scales = {f"layers.{layer}.mlp.down_proj": 1.0 for layer in range(5)}
    scales.update({f"layers.{layer}.self_attn.q_proj": 30.0 for layer in range(5)})
    scales["layers.1.mlp.down_proj"] = 20.0
    scales["layers.2.mlp.down_proj"] = 20.5
    result = calibration.drop_outliers(scales)
    assert [name for name, value in result.items() if value is None] == ["layers.2.mlp.down_proj"]
    assert result["layers.1.mlp.down_proj"] == 20.0 and result["layers.0.self_attn.q_proj"] == 30.0


def test_unknown_model_config_points_to_the_calibration_tool():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.quant_context(_config(num_hidden_layers=2), "fp8")


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), True, "0.01", 1])
def test_invalid_scales_are_refused(tmp_path, value):
    config = _config()
    scales = {name: 0.01 for name in quantization.projection_names(config)}
    scales["layers.3.mlp.down_proj"] = value
    with pytest.raises(ValueError, match="layers.3.mlp.down_proj"):
        quantization.load_activation_scales(config, _table(tmp_path, config, scales))


@pytest.mark.parametrize("change", ["missing", "unknown"])
def test_partial_or_foreign_tables_are_refused(tmp_path, change):
    config = _config()
    scales = {name: 0.01 for name in quantization.projection_names(config)}
    if change == "missing":
        del scales["layers.2.self_attn.q_proj"]
    else:
        scales["lm_head"] = 0.01
    with pytest.raises(ValueError, match="exactly the decoder projections"):
        quantization.load_activation_scales(config, _table(tmp_path, config, scales))


def test_null_scales_leave_their_projection_unquantized(tmp_path):
    config = _config()
    scales = {name: 0.01 for name in quantization.projection_names(config)}
    scales["layers.5.mlp.down_proj"] = None
    loaded = quantization.load_activation_scales(config, _table(tmp_path, config, scales))
    assert "layers.5.mlp.down_proj" not in loaded and len(loaded) == len(scales) - 1


def test_context_quantizes_every_decoder_projection_and_nothing_else():
    config = _config()
    context = quantization.quant_context(config, "fp8")
    names = set(quantization.projection_names(config)) - {"layers.2.mlp.down_proj"}
    assert len(names) == 167 and all(context.should_quantize(name) for name in names)
    assert not context.should_quantize("layers.2.mlp.down_proj")
    for layer in (0, 1, 26, 27):
        assert not any(context.should_quantize(f"layers.{layer}.{stem}") for stem in quantization.PROJECTIONS)
    for name in ("lm_head", "layers.0.input_layernorm", "transformer.layers.0.attention.q_proj",
                 "vision_projection.linear_1"):
        assert not context.should_quantize(name)
    with pytest.raises(NotImplementedError, match="nvfp4"):
        quantization.quant_context(config, "nvfp4")


def test_quantized_checkpoints_are_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral3"}), encoding="utf-8")
    quantization.refuse_quantized_checkpoint(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "fp8"}}))
    with pytest.raises(ValueError, match="already quantized"):
        quantization.refuse_quantized_checkpoint(tmp_path)
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "hf_quant_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="already quantized"):
        quantization.refuse_quantized_checkpoint(tmp_path)


@pytest.mark.parametrize("changes", [
    {"precision": "fp32", "quantization": "fp8"},
    {"precision": "bf16", "quantization": "nvfp4"},
])
def test_fp8_needs_the_bf16_graph_before_assets_are_opened(tmp_path, monkeypatch, changes):
    def assets_must_not_be_opened(*_args):
        raise AssertionError("Unsupported requests must fail before checkpoint loading")

    monkeypatch.setattr(model.Config, "from_dir", assets_must_not_be_opened)
    request = BuildRequest(model_dir=tmp_path, output_path=tmp_path / "model.bundle", family="lighton_ocr",
                           task="images_text_to_text", precision="bf16")
    with pytest.raises(ValueError):
        model.build(replace(request, **changes), object())


def test_calibration_hooks_map_transformers_modules():
    stem = "model.language_model.layers.7."
    assert calibration.scale_names(stem + "self_attn.q_proj") == (
        "layers.7.self_attn.q_proj", "layers.7.self_attn.k_proj", "layers.7.self_attn.v_proj")
    assert calibration.scale_names(stem + "self_attn.o_proj") == ("layers.7.self_attn.o_proj",)
    assert calibration.scale_names(stem + "mlp.gate_proj") == ("layers.7.mlp.gate_proj", "layers.7.mlp.up_proj")
    assert calibration.scale_names(stem + "mlp.down_proj") == ("layers.7.mlp.down_proj",)
    # k, v and up read the same inputs as q and gate: not hooked twice.
    for name in ("self_attn.k_proj", "self_attn.v_proj", "mlp.up_proj", "input_layernorm"):
        assert calibration.scale_names(stem + name) == ()
    for name in ("model.vision_encoder.transformer.layers.7.attention.q_proj",
                 "model.vision_projection.linear_1", "lm_head"):
        assert calibration.scale_names(name) == ()


def test_calibration_cli_parses_both_commands(monkeypatch):
    calls = []
    monkeypatch.setattr(calibration, "fetch_images", lambda *args: calls.append(("fetch", args)))
    monkeypatch.setattr(calibration, "calibrate", lambda *args: calls.append(("calibrate", args)))
    calibration.main(["fetch", "--out", "images"])
    calibration.main(["calibrate", "--model-dir", "model", "--images", "images"])
    assert calls == [("fetch", (Path("images"), 64, 32, 24)), ("calibrate", (Path("model"), Path("images"), 1024))]


@pytest.mark.gpu
@pytest.mark.trt
def test_one_fp8_projection_on_the_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("The FP8 projection test requires a CUDA GPU")
    import tensorrt as trt

    rng = np.random.default_rng(0)
    activation = torch.from_numpy(rng.standard_normal((40, 64)).astype(np.float32)).to(torch.bfloat16).cuda()
    weight = rng.standard_normal((32, 64)).astype(np.float32) * 0.1
    name = "layers.0.self_attn.q_proj"
    context = quantization.QuantContext({name: float(activation.abs().max()) / 448})
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    source = network.add_input("x", trt.bfloat16, tuple(activation.shape))
    output = context.matmul(network, source, weight, name)
    output.name = "y"
    network.mark_output(output)
    options = builder.create_builder_config()
    context.configure(options)
    plan = builder.build_serialized_network(network, options)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info.upper() or "E4M3" in info.upper()
    execution = engine.create_execution_context()
    result = torch.empty((40, 32), dtype=torch.bfloat16, device="cuda")
    execution.set_tensor_address("x", activation.data_ptr())
    execution.set_tensor_address("y", result.data_ptr())
    stream = torch.cuda.current_stream()
    assert execution.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    expected = activation.float().cpu().numpy() @ weight.T
    actual = result.float().cpu().numpy()
    cosine = (actual * expected).sum() / np.linalg.norm(actual) / np.linalg.norm(expected)
    assert cosine > 0.999
