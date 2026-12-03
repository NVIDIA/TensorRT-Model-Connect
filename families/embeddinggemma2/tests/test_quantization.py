# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization: weight quantizer, scale lookup, graph routing, build options."""

import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest

from families.embeddinggemma2 import calibrate_fp8_scales, model, quantization
from families.embeddinggemma2.config import Config
from families.embeddinggemma2.quantization import (
    FP8Context,
    load_activation_scales,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)
from families.embeddinggemma2.tests.test_config import tiny_config
from families.embeddinggemma2.tests.test_graph import Network, Tensor, graph, weights  # noqa: F401

ml_dtypes = pytest.importorskip("ml_dtypes")


def _config():
    return Config.from_dict(tiny_config())


def _scales(config, value=0.02):
    return {name: value for name in projection_names(config)}


def _write_table(path, config, params, scales):
    path.write_text(json.dumps({scale_key(config, params): scales}), encoding="utf-8")
    return path


def test_quantize_fp8_weight_scale_and_bytes():
    weight = np.random.default_rng(0).normal(size=(64, 128)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() * 0.07


def test_quantize_fp8_weight_rejects_zero_and_non_finite():
    with pytest.raises(ValueError):
        quantize_fp8_weight(np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        quantize_fp8_weight(np.array([[np.nan, 1.0]], dtype=np.float32))


def test_recipe_covers_attention_and_mlp_of_every_layer():
    names = projection_names(_config())
    assert len(names) == 2 * 7
    assert "layers.1.self_attn.o_proj" in names
    assert not any("ple" in name or "embedding" in name for name in names)


def test_scale_key_holds_config_and_weight_fingerprint():
    config = _config()
    params = weights(config)
    key = scale_key(config, params)
    assert key.startswith("embedding_gemma2-h4-l2-i8-v16-e6-w")
    changed = dict(params)
    changed["layers.0.self_attn.q_proj.weight"] = params["layers.0.self_attn.q_proj.weight"] * 2
    assert scale_key(config, changed) != key


def test_unknown_checkpoint_names_the_calibration_tool(tmp_path):
    config = _config()
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({"other": {}}), encoding="utf-8")
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        load_activation_scales(config, weights(config), path)


def test_scale_table_must_match_the_recipe(tmp_path):
    config = _config()
    params = weights(config)
    scales = _scales(config)
    del scales["layers.0.mlp.down_proj"]
    with pytest.raises(ValueError, match="missing"):
        load_activation_scales(
            config, params, _write_table(tmp_path / "a.json", config, params, scales)
        )
    scales = {**_scales(config), "layers.0.ple_block.per_layer_projection": 0.1}
    with pytest.raises(ValueError, match="unexpected"):
        load_activation_scales(
            config, params, _write_table(tmp_path / "b.json", config, params, scales)
        )
    scales = {**_scales(config), "layers.0.mlp.up_proj": 0.0}
    with pytest.raises(ValueError, match="positive or null"):
        load_activation_scales(
            config, params, _write_table(tmp_path / "c.json", config, params, scales)
        )


def test_null_scale_leaves_projection_unquantized(tmp_path):
    config = _config()
    params = weights(config)
    scales = {**_scales(config), "layers.1.mlp.down_proj": None}
    path = _write_table(tmp_path / "s.json", config, params, scales)
    context = FP8Context(load_activation_scales(config, params, path))
    assert not context.covers("layers.1.mlp.down_proj")
    assert context.covers("layers.0.mlp.down_proj")
    with pytest.raises(ValueError):
        FP8Context({"layers.0.mlp.down_proj": None})


def test_committed_scales_cover_the_recipe():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        layers = int(key.split("-l")[1].split("-")[0])
        expected = {
            f"layers.{i}.{stem}" for i in range(layers) for stem in quantization.PROJECTIONS
        }
        assert set(scales) == expected, key
        values = [value for value in scales.values() if value is not None]
        assert values and all(value > 0 for value in values), key


def test_quantized_checkpoint_is_refused():
    config = _config()
    params = weights(config)
    with pytest.raises(ValueError, match="already quantized"):
        quantization.create_context(
            {"quantization_config": {"quant_method": "modelopt"}}, config, params, []
        )
    with pytest.raises(ValueError, match="already quantized"):
        quantization.create_context(
            {}, config, params, ["language_model.layers.0.mlp.up_proj.weight_scale"]
        )


class _RecordingQuant:
    """Stands in for FP8Context: records routed names and runs a plain matmul."""

    def __init__(self, names):
        self.names = set(names)
        self.routed = []

    def covers(self, name):
        return name in self.names

    def linear(self, network, tensor, weight, name):
        self.routed.append(name)
        return Tensor(tensor.values @ weight.T, tensor.dtype)


def test_graph_routes_exactly_the_recipe_projections(graph):  # noqa: F811
    config = _config()
    params = weights(config)
    ids = Tensor(np.array([2, 5, 6, 1], dtype=np.int32), "int32")
    positions = Tensor(np.arange(4, dtype=np.int32), "int32")
    plain = graph.encode(Network(), ids, positions, config, params, "fp32", 32)
    quant = _RecordingQuant(projection_names(config))
    routed = graph.encode(Network(), ids, positions, config, params, "fp32", 32, quant)
    assert sorted(quant.routed) == sorted(projection_names(config))
    np.testing.assert_allclose(routed.values, plain.values, rtol=1e-6, atol=1e-7)


def _request(tmp_path, **kwargs):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="embeddinggemma2",
        task="embedding",
        precision="bf16",
        max_sequence_length=16,
    )
    return replace(request, **kwargs)


@pytest.mark.parametrize(
    "options", [{"quantization": "nvfp4"}, {"quantization": "fp8", "precision": "fp32"}]
)
def test_unsupported_quantized_builds_fail_before_checkpoint(tmp_path, options):
    with pytest.raises(ValueError):
        model.build(_request(tmp_path, **options), None)


def test_fp8_build_passes_the_context_to_the_engine(tmp_path, monkeypatch):
    raw = copy.deepcopy(tiny_config())
    (tmp_path / "config.json").write_text(json.dumps(raw))
    (tmp_path / "tokenizer.json").write_bytes(b"tokenizer")
    config = Config.from_dict(raw)
    params = weights(config)
    monkeypatch.setattr(model, "load_weights", lambda *args: params)
    monkeypatch.setattr(model, "tensor_names", lambda directory: [])
    monkeypatch.setattr(
        quantization, "load_activation_scales", lambda config, params: _scales(config)
    )
    calls = []
    monkeypatch.setattr(model, "build_engine", lambda *args: calls.append(args) or b"plan")
    writer = SimpleNamespace(
        set_header=lambda **kw: None, add_bytes=lambda *a: None, add_json=lambda *a: None
    )
    model.build(_request(tmp_path, quantization="fp8"), writer)
    assert isinstance(calls[0][5], FP8Context)
    assert set(calls[0][5].input_scales) == set(projection_names(config))
    model.build(_request(tmp_path, quantization="none"), writer)
    assert calls[1][5] is None


def test_calibration_tool_maps_module_names_and_outliers():
    match = calibrate_fp8_scales._PROJECTION_NAME.search("language_model.layers.3.mlp.down_proj")
    assert match is not None and match.groups() == ("3", "mlp.down_proj")
    assert calibrate_fp8_scales._PROJECTION_NAME.search("layers.3.mlp.down_proj.input") is None
    assert (
        calibrate_fp8_scales._PROJECTION_NAME.search("layers.3.ple_block.per_layer_projection")
        is None
    )
    scales = {f"layers.{i}.mlp.down_proj": 1.0 for i in range(5)}
    scales["layers.4.mlp.down_proj"] = 21.0
    split = calibrate_fp8_scales.split_outliers(scales)
    assert split["layers.4.mlp.down_proj"] is None and split["layers.0.mlp.down_proj"] == 1.0


def test_calibration_tool_cli_parses_both_commands(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(calibrate_fp8_scales, "fetch_texts", lambda *a: seen.update(fetch=a))
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *a: seen.update(calibrate=a))
    monkeypatch.setattr("sys.argv", ["x", "fetch", "--out", str(tmp_path / "t.jsonl")])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv", ["x", "calibrate", "--model-dir", str(tmp_path), "--texts", "t.jsonl"]
    )
    calibrate_fp8_scales.main()
    assert seen["fetch"] == (tmp_path / "t.jsonl", 256, 0)
    assert seen["calibrate"] == (tmp_path, Path("t.jsonl"), 512)


def _engine_config():
    raw = copy.deepcopy(tiny_config())
    raw["text_config"].update(
        hidden_size=256,
        intermediate_size=1024,
        hidden_size_per_layer_input=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        embedding_dim=32,
        vocab_size=64,
        sliding_window=4,
        per_layer_config={"01": {"head_dim": 128, "num_key_value_heads": 1}},
    )
    return Config.from_dict(raw)


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engine_builds_smaller_with_fp8_layers():
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    config = _engine_config()
    rng = np.random.default_rng(0)
    params = {
        key: rng.normal(0, 0.05, shape).astype(np.float32)
        for key, shape in config.weight_shapes().items()
    }
    for key in params:
        if key.endswith(("norm.weight", "layernorm.weight", "layer_scalar")):
            params[key].fill(1)
    plain = model.build_engine(config, params, 32, "bf16")
    quant = FP8Context(_scales(config, 0.01))
    try:
        quantized = model.build_engine(config, params, 32, "bf16", False, quant)
    except RuntimeError:
        if tuple(int(part) for part in trt.__version__.split(".")[:2]) < (11, 4):
            pytest.skip("TensorRT 11.1 cannot build this FP8 graph on B200; TensorRT 11.4 can")
        raise
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(quantized)
    names = {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)}
    assert names == {"token_id", "position_id", "hidden_states"}
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info or "e4m3" in info.lower()
    assert len(quantized) < len(plain)
