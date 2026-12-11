# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the YOLOv10 convolutions."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from families.yolov10 import calibrate_fp8_scales as calibration  # noqa: E402
from families.yolov10 import model  # noqa: E402
from families.yolov10 import quantization as fp8  # noqa: E402

_X_KEY_PREFIX = "yolov10x-k80-s640x640-"


class _Checkpoint:
    def __init__(self, tensors: dict[str, np.ndarray]) -> None:
        self.tensors = tensors

    def tensor(self, name: str) -> np.ndarray:
        return self.tensors[name]


def _raw(**overrides):
    raw = {"model": "yolov10x.yaml", "task": "detect", "names": {str(i): str(i) for i in range(80)}}
    raw.update(overrides)
    return raw


def _key_checkpoint(stem: float = 1.0, head: float = 2.0) -> _Checkpoint:
    return _Checkpoint(
        {
            "model.model.0.conv.weight": np.full((2, 3, 1, 1), stem / 6, dtype=np.float32),
            "model.model.23.one2one_cv3.0.2.weight": np.full(
                (2, 1, 1, 1), head / 2, dtype=np.float32
            ),
        }
    )


def _table() -> dict:
    path = Path(fp8.__file__).parent / fp8.ACTIVATION_SCALES_FILENAME
    return json.loads(path.read_text(encoding="utf-8"))


def test_weight_scale_is_channel_amax_over_448() -> None:
    weight = np.random.RandomState(0).randn(32, 16, 3, 3).astype(np.float32)
    weight[5] *= 40.0
    packed, scales = fp8.quantize_fp8_weight(weight)
    expected = np.abs(weight.reshape(32, -1)).max(axis=1) / 448.0
    np.testing.assert_allclose(scales, expected, rtol=1e-7)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scales.reshape(-1, 1, 1, 1)
    # e4m3 keeps 3 mantissa bits: the relative error of a normal value is at most 2^-4.
    assert np.all(
        np.abs(restored - weight) <= np.abs(weight) / 16 + scales.reshape(-1, 1, 1, 1) * 2**-9
    )
    # The largest value of every channel maps to 448 exactly.
    assert np.all(
        np.abs(packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)).reshape(32, -1).max(1)
        == 448
    )


def test_zero_channel_is_kept_zero_and_all_zero_weight_is_rejected() -> None:
    weight = np.ones((16, 16, 1, 1), dtype=np.float32)
    weight[3] = 0.0
    packed, scales = fp8.quantize_fp8_weight(weight)
    assert scales[3] == np.float32(1.0 / 448.0)
    assert not packed[3].any()
    with pytest.raises(ValueError, match="all zero"):
        fp8.quantize_fp8_weight(np.zeros((16, 16, 1, 1), dtype=np.float32))
    weight[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        fp8.quantize_fp8_weight(weight)


@pytest.mark.parametrize(
    ("shape", "groups", "expected"),
    [
        ((80, 3, 3, 3), 1, False),  # stem: 3 input channels
        ((160, 1, 3, 3), 160, False),  # depthwise
        ((160, 1, 7, 7), 160, False),  # reparameterised large-kernel depthwise
        ((64, 160, 1, 1), 1, True),
        ((320, 160, 3, 3), 1, True),
        ((80, 320, 1, 1), 1, True),  # head class-score output (80 classes)
        ((84, 320, 1, 1), 1, False),  # output channels not a multiple of 16
    ],
)
def test_selection_is_dense_convolutions_with_16_aligned_channels(shape, groups, expected) -> None:
    assert fp8.is_quantized(shape, groups) is expected


def test_scale_key_names_the_model_config_and_weights() -> None:
    key = fp8.scale_key(_raw(), _key_checkpoint())
    assert key == "yolov10x-k80-s640x640-w1.0000e+00-2.0000e+00"
    assert fp8.scale_key(_raw(imgsz=[480, 640]), _key_checkpoint()).startswith(
        "yolov10x-k80-s480x640-"
    )
    assert fp8.scale_key(_raw(), _key_checkpoint(stem=1.5)) != key


def test_committed_table_covers_yolov10x_only_and_is_valid() -> None:
    table = _table()
    assert len(table) == 1
    (key,) = table
    assert key.startswith(_X_KEY_PREFIX)
    scales = table[key]
    assert len(scales) == 108
    assert all(name.startswith("model.model.") for name in scales)
    assert all(value is None or (np.isfinite(value) and value > 0) for value in scales.values())
    # The stem and the depthwise steps are not in the table.
    assert "model.model.0" not in scales
    assert "model.model.5.cv2" not in scales


def test_unknown_model_config_names_the_calibration_tool() -> None:
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        fp8.load_activation_scales("yolov10n-k80-s640x640-w1.0000e+00-1.0000e+00")


def test_request_validation(tmp_path: Path) -> None:
    checkpoint = _key_checkpoint()
    with pytest.raises(NotImplementedError, match="fp8"):
        fp8.quant_context(tmp_path, _raw(), checkpoint, "nvfp4", precision="fp16")
    with pytest.raises(ValueError, match="precision fp16"):
        fp8.quant_context(tmp_path, _raw(), checkpoint, "fp8", precision="fp32")
    with pytest.raises(ValueError, match="already quantized"):
        fp8.quant_context(
            tmp_path,
            _raw(quantization_config={"quant_method": "fp8"}),
            checkpoint,
            "fp8",
            precision="fp16",
        )
    (tmp_path / "hf_quant_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="already quantized"):
        fp8.quant_context(tmp_path, _raw(), checkpoint, "fp8", precision="fp16")


def test_context_rejects_bad_scales_and_reports_missing_or_unused_ones() -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        fp8.ConvQuantContext({"a": 0.0})
    context = fp8.ConvQuantContext({"model.model.1": 0.1, "model.model.99": 0.1})
    weight = np.ones((32, 16, 3, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="no activation scale"):
        context.convolution(None, None, weight, np.zeros(32), "model.model.2.cv1", dtype=np.float16)
    context.eligible.add("model.model.1")
    with pytest.raises(ValueError, match="model.model.99"):
        context.check_complete()


def test_unselected_and_null_convolutions_take_the_unquantized_path(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        fp8.graph, "convolution", lambda *args, **kwargs: calls.append(kwargs["groups"]) or "fp16"
    )
    context = fp8.ConvQuantContext({"model.model.3": None})
    depthwise = np.ones((32, 1, 3, 3), dtype=np.float32)
    assert (
        context.convolution(None, None, depthwise, np.zeros(32), "dw", groups=32, dtype=np.float16)
        == "fp16"
    )
    dense = np.ones((32, 16, 3, 3), dtype=np.float32)
    assert (
        context.convolution(None, None, dense, np.zeros(32), "model.model.3", dtype=np.float16)
        == "fp16"
    )
    assert calls == [32, 1]
    assert context.quantized == []
    context.check_complete()


def test_build_accepts_fp8_and_refuses_other_quantization(tmp_path: Path, monkeypatch) -> None:
    request = SimpleNamespace(
        dynamic_kv_cache=False,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        task="image_to_boxes",
        quantization="int8",
        fp32_layers=None,
        mtp_seq_len=None,
        max_prefill_tokens=None,
        max_sequence_length=1,
        model_dir=tmp_path,
        precision="fp16",
        verbose=False,
        backend="trt",
    )
    with pytest.raises(NotImplementedError, match="int8"):
        model.build(request, None)
    request.quantization = "fp8"
    seen = {}
    monkeypatch.setattr(model, "_read_config", lambda directory: _raw())
    monkeypatch.setattr(model.Checkpoint, "open", lambda directory: "checkpoint")
    monkeypatch.setattr(
        model.fp8,
        "quant_context",
        lambda directory, raw, checkpoint, quantization, precision: (
            seen.update(quantization=quantization, precision=precision) or "context"
        ),
    )

    def fake_engine(raw, checkpoint, precision, verbose, quant=None):
        seen["quant"] = quant
        raise RuntimeError("stop")

    monkeypatch.setattr(model, "_build_engine", fake_engine)
    with pytest.raises(RuntimeError, match="stop"):
        model.build(request, None)
    assert seen == {"quantization": "fp8", "precision": "fp16", "quant": "context"}


def test_calibration_names_match_the_builder() -> None:
    assert calibration.checkpoint_name("model.model.2.cv1.conv.weight") == "model.model.2.cv1"
    assert (
        calibration.checkpoint_name("model.model.10.attn.qkv.conv.weight")
        == "model.model.10.attn.qkv"
    )
    assert (
        calibration.checkpoint_name("model.model.23.one2one_cv3.0.2.weight")
        == "model.model.23.one2one_cv3.0.2"
    )
    assert (
        calibration.checkpoint_name("model.model.8.m.0.cv1.2.conv.conv.weight")
        == "model.model.8.m.0.cv1.2"
    )
    assert (
        calibration.checkpoint_name("model.model.8.m.0.cv1.2.conv1.conv.weight")
        == "model.model.8.m.0.cv1.2"
    )


def test_calibration_outlier_rule_is_per_kind() -> None:
    shapes = {f"p{i}": (16, 16, 1, 1) for i in range(5)} | {
        f"s{i}": (16, 16, 3, 3) for i in range(3)
    }
    amax = {f"p{i}": 10.0 for i in range(4)} | {"p4": 250.0, "s0": 1.0, "s1": 1.0, "s2": 19.0}
    table, excluded = calibration.split_outliers(amax, shapes)
    assert excluded == ["p4"]
    assert table["p4"] is None
    assert table["p0"] == pytest.approx(10.0 / 448.0)
    assert table["s2"] == pytest.approx(19.0 / 448.0)
    with pytest.raises(RuntimeError, match="non-positive"):
        calibration.split_outliers({"p0": 0.0}, {"p0": (16, 16, 1, 1)})


def test_calibration_letterbox_matches_the_runtime_layout(tmp_path: Path) -> None:
    from PIL import Image

    Image.new("RGB", (64, 32), (255, 0, 0)).save(tmp_path / "img_00000.jpg")
    pixels = calibration.letterbox(tmp_path / "img_00000.jpg", 64, 64)
    assert pixels.shape == (1, 3, 64, 64)
    assert pixels[0, :, 0, 0] == pytest.approx([114 / 255] * 3)
    assert pixels[0, 0, 32, 32] > 0.9 and pixels[0, 1, 32, 32] < 0.1


def test_calibration_cli_parses_both_commands(monkeypatch, tmp_path: Path) -> None:
    seen = []
    monkeypatch.setattr(
        calibration, "fetch_images", lambda out, count: seen.append(("fetch", out, count))
    )
    monkeypatch.setattr(
        calibration, "calibrate", lambda directory, images, count: seen.append(("calibrate", count))
    )
    calibration.main(["fetch", "--out", str(tmp_path)])
    calibration.main(["calibrate", "--model-dir", str(tmp_path), "--images", str(tmp_path)])
    assert seen == [("fetch", tmp_path, 800), ("calibrate", 256)]


def test_fp8_convolution_engine_matches_numpy() -> None:
    """A tiny engine: one FP8 convolution against a float32 convolution of the same values."""
    import torch

    rng = np.random.RandomState(3)
    weight = rng.randn(32, 16, 3, 3).astype(np.float32) * 0.1
    bias = rng.randn(32).astype(np.float32) * 0.1
    pixels = rng.rand(1, 16, 20, 20).astype(np.float32)
    scale = float(np.abs(pixels).max() / 448.0)
    context = fp8.ConvQuantContext({"conv": scale})

    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    source = network.add_input("x", trt.float32, pixels.shape)
    hidden = network.add_cast(source, trt.float16).get_output(0)
    output = context.convolution(network, hidden, weight, bias, "conv", padding=1, dtype=np.float16)
    output = network.add_cast(output, trt.float32).get_output(0)
    output.name = "y"
    network.mark_output(output)
    config = builder.create_builder_config()
    fp8.configure_build(config)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None and context.quantized == ["conv"]
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    layers = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    assert "FP8" in layers or "Fp8" in layers or "e4m3" in layers.lower()

    inputs = torch.from_numpy(pixels).cuda()
    result = torch.zeros((1, 32, 20, 20), dtype=torch.float32, device="cuda")
    execution = engine.create_execution_context()
    execution.set_tensor_address("x", inputs.data_ptr())
    execution.set_tensor_address("y", result.data_ptr())
    stream = torch.cuda.current_stream()
    assert execution.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    expected = torch.nn.functional.conv2d(
        inputs.cpu(), torch.from_numpy(weight), torch.from_numpy(bias), padding=1
    ).numpy()
    error = np.abs(result.cpu().numpy() - expected)
    assert np.isfinite(result.cpu().numpy()).all()
    # FP8 keeps about 2 significant digits on both operands; the sum of 144 products drifts
    # by a few percent of the output range.
    assert error.max() < 0.08 * np.abs(expected).max()


def test_fp8_e2e_case_and_oracle() -> None:
    from families.yolov10.tests.test_e2e import CASES, _assert_fp8_matches_reference

    manifest, case = CASES["yolov10x-fp8"]
    assert manifest["quantization"] == "fp8" and case["premerge"] is True
    expected = np.asarray(
        [[10, 10, 110, 110, 0.90, 2], [200, 200, 300, 300, 0.24, 0]], dtype=np.float32
    )

    def check(boxes, scores, classes) -> None:
        actual = {"boxes": boxes, "scores": scores, "classes": classes}
        _assert_fp8_matches_reference(actual, expected, 1.0, 0.0, 0.0, case)

    check([10.5, 10, 110, 110.5], [0.895], [2])
    # a near-tie detection may appear or vanish
    check([10.5, 10, 110, 110.5, 200, 200, 300, 300], [0.895, 0.251], [2, 0])
    with pytest.raises(AssertionError, match="missed"):
        check([], [], [])
    with pytest.raises(AssertionError, match="no reference match"):
        check([10.5, 10, 110, 110.5, 12, 11, 109, 111], [0.895, 0.49], [2, 2])
    with pytest.raises(AssertionError, match="score error"):
        check([10.5, 10, 110, 110.5], [0.87], [2])
    with pytest.raises(AssertionError, match="IoU"):
        check([14, 10, 110, 110], [0.895], [2])
