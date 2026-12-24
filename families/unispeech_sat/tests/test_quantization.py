# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UniSpeech-SAT FP8 self-quantization: weight scales, scale table, graph rewrite, refusals, tool."""

import json
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from families.unispeech_sat import calibrate_fp8_scales as calibration
from families.unispeech_sat import quantization
from families.unispeech_sat.model import build
from tools.variant_coverage import covers_variant

COMMITTED = Path(quantization.__file__).with_name(quantization.ACTIVATION_SCALES_FILENAME)
MATMUL = "/model/unispeech_sat/encoder/layers.0/attention/q_proj/MatMul"


def _norm(bias):
    return {"unispeech_sat.encoder.layer_norm.bias": np.asarray(bias, dtype=np.float32)}


def _request(**changes):
    values = {
        "task": "audio_to_speaker_embedding",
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


def _graph(path, weight, work_type=np.float16):
    """One projection named like the exported encoder: ``x @ weight.T``."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    elem = TensorProto.FLOAT16 if work_type == np.float16 else TensorProto.FLOAT
    rows, columns = weight.shape
    node = helper.make_node("MatMul", ["x", "w"], ["y"], name=MATMUL)
    graph = helper.make_graph(
        [node],
        "projection",
        [helper.make_tensor_value_info("x", elem, [8, columns])],
        [helper.make_tensor_value_info("y", elem, [8, rows])],
        [numpy_helper.from_array(np.ascontiguousarray(weight.T.astype(work_type)), "w")],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", quantization.ONNX_OPSET)]
    )
    onnx.save(model, str(path))
    return path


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


def test_projection_and_state_names():
    names = quantization.projection_names(12)
    assert len(names) == 6 * 12 == len(set(names))
    assert names[:6] == [f"layer.0.{stem}" for stem in quantization.STEMS]
    assert (
        quantization.state_name("layer.3.q")
        == "unispeech_sat.encoder.layers.3.attention.q_proj.weight"
    )
    assert (
        quantization.state_name("layer.3.o")
        == "unispeech_sat.encoder.layers.3.attention.out_proj.weight"
    )
    assert (
        quantization.state_name("layer.11.fc2")
        == "unispeech_sat.encoder.layers.11.feed_forward.output_dense.weight"
    )


def test_scale_key_tells_checkpoints_apart():
    first = quantization.scale_key(_norm([0.1, -0.2, 0.3, 9.0]))
    assert first == "unispeech_sat-h768-l12-+0.1000_-0.2000_+0.3000"
    assert quantization.scale_key(_norm([0.1, -0.2, 0.31])) != first
    assert quantization.scale_key(_norm([0.1, -0.2, 0.3]), layers=24) != first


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
        # q, k and v read the same hidden states.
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


def test_graph_rewrite_inserts_fp8_quantize_and_dequantize(tmp_path):
    onnx = pytest.importorskip("onnx")
    weight = np.random.default_rng(0).standard_normal((4, 16)).astype(np.float32)
    path = _graph(tmp_path / "graph.onnx", weight)
    context = quantization.QuantContext(
        {"layer.0.q": 0.01}, {quantization.state_name("layer.0.q"): weight}
    )
    context.quantize_graph(path)
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    assert [node.op_type for node in model.graph.node] == [
        "QuantizeLinear",
        "DequantizeLinear",
        "DequantizeLinear",
        "MatMul",
    ]
    tensors = {tensor.name: tensor for tensor in model.graph.initializer}
    assert "w" not in tensors
    stored = tensors["layer.0.q.weight_fp8"]
    assert stored.data_type == onnx.TensorProto.FLOAT8E4M3FN and list(stored.dims) == [16, 4]
    assert tensors["layer.0.q.input_scale"].data_type == onnx.TensorProto.FLOAT16
    packed, _ = quantization.quantize_fp8_weight(weight.T)
    assert stored.raw_data == packed.tobytes()


def test_graph_rewrite_refuses_missing_projections(tmp_path):
    weight = np.ones((4, 16), dtype=np.float32)
    path = _graph(tmp_path / "graph.onnx", weight)
    scales = {"layer.0.q": 0.01, "layer.0.k": 0.01}
    context = quantization.QuantContext(scales, {quantization.state_name("layer.0.q"): weight})
    with pytest.raises(ValueError, match="layer.0.k"):
        context.quantize_graph(path)


def test_quantized_checkpoints_are_refused(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "unispeech-sat"}), encoding="utf-8"
    )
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
    stem = "unispeech_sat.encoder.layers.7."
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
    assert calibration.short_name("projector") is None
    assert calibration.short_name("tdnn.0.kernel") is None


def test_calibration_cli_parses_both_commands(monkeypatch):
    calls = []
    monkeypatch.setattr(calibration, "fetch_clips", lambda *args: calls.append(("fetch", args)))
    monkeypatch.setattr(calibration, "calibrate", lambda *args: calls.append(("calibrate", args)))
    calibration.main(["fetch", "--out", "clips"])
    calibration.main(["calibrate", "--model-dir", "model", "--clips", "clips"])
    assert calls == [("fetch", (Path("clips"), 96)), ("calibrate", (Path("model"), Path("clips")))]


@pytest.mark.gpu
@covers_variant(precision="fp16", quantization="fp8")
def test_one_fp8_projection_on_the_gpu(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    import tensorrt as trt

    rng = np.random.default_rng(0)
    activation = rng.standard_normal((8, 64)).astype(np.float16)
    weight = rng.standard_normal((32, 64)).astype(np.float32) * 0.1
    path = _graph(tmp_path / "graph.onnx", weight)
    scales = {"layer.0.q": float(np.abs(activation).max()) / 448}
    quantization.QuantContext(
        scales, {quantization.state_name("layer.0.q"): weight}
    ).quantize_graph(path)
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    assert trt.OnnxParser(network, logger).parse_from_file(str(path))
    options = builder.create_builder_config()
    options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    plan = builder.build_serialized_network(network, options)
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info.upper() or "E4M3" in info.upper()
    execution = engine.create_execution_context()
    x = torch.from_numpy(activation).cuda()
    y = torch.empty((8, 32), dtype=torch.float16, device="cuda")
    execution.set_tensor_address("x", x.data_ptr())
    execution.set_tensor_address("y", y.data_ptr())
    stream = torch.cuda.current_stream()
    execution.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    expected = activation.astype(np.float32) @ weight.T
    actual = y.float().cpu().numpy()
    cosine = (actual * expected).sum() / np.linalg.norm(actual) / np.linalg.norm(expected)
    assert cosine > 0.999
