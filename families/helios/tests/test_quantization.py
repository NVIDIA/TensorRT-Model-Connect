# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helios FP8 / NVFP4 quantization: weight formats, projection coverage, scales, tiny engines."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from diffusers import HeliosTransformer3DModel  # noqa: E402

from families.helios import calibrate_fp8_scales, model  # noqa: E402
from families.helios import quantization as quantization_module  # noqa: E402
from families.helios.graphs import DenoiserGraph  # noqa: E402
from families.helios.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    NVFP4_PROJECTIONS,
    PROJECTIONS,
    SUPPORTED,
    Fp8Linear,
    Nvfp4Linear,
    apply,
    dequantize_nvfp4_weight,
    load_activation_scales,
    projection_names,
    quantize_fp8_weight,
    quantize_nvfp4_weight,
    quantized_blocks,
    scale_key,
)

_HELIOS_BASE = SimpleNamespace(
    attention_head_dim=128, num_attention_heads=40, num_layers=40, ffn_dim=13824
)
_LAYERS = 7


def _tiny_transformer(layers: int = _LAYERS) -> HeliosTransformer3DModel:
    torch.manual_seed(0)
    return HeliosTransformer3DModel(
        num_attention_heads=2,
        attention_head_dim=64,
        text_dim=64,
        freq_dim=32,
        ffn_dim=256,
        num_layers=layers,
        rope_dim=(24, 20, 20),
    ).to(torch.bfloat16)


def _scales(layers: int = _LAYERS, value: float = 0.02) -> dict[str, float]:
    return dict.fromkeys(projection_names(layers), value)


def test_scale_key_blocks_and_projection_names() -> None:
    assert scale_key(_HELIOS_BASE) == "helios-h5120-l40-i13824"
    assert quantized_blocks(40) == range(3, 37)
    names = projection_names(40)
    assert len(names) == 34 * 6 == len(set(names))
    assert names[0] == "blocks.3.attn1.to_q"
    assert names[-1] == "blocks.36.ffn.net.2"
    assert set(NVFP4_PROJECTIONS) <= set(PROJECTIONS)
    assert model.QUANTIZATIONS == SUPPORTED
    with pytest.raises(ValueError, match="more than 6 blocks"):
        quantized_blocks(6)


def test_fp8_weight_scale_is_amax_over_448_in_bf16() -> None:
    weight = torch.randn(64, 32) * 0.05
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == torch.float8_e4m3fn and packed.shape == weight.shape
    assert scale.dtype == torch.bfloat16
    assert float(scale) == pytest.approx(float(weight.abs().max()) / FP8_E4M3_MAX, rel=4e-3)
    restored = packed.float() * scale.float()
    assert torch.allclose(restored, weight, atol=float(scale) * 16, rtol=0.07)


@pytest.mark.parametrize("weight", [torch.zeros(4, 16), torch.full((4, 16), float("nan"))])
def test_weights_without_a_finite_amax_are_rejected(weight) -> None:
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(weight)
    with pytest.raises(ValueError, match="amax"):
        quantize_nvfp4_weight(weight)


def test_nvfp4_packs_low_nibble_first_and_rounds_ties_to_even() -> None:
    # amax 5.25: global scale 5.25 / 2688 = 2**-9 and block scale 448 are exact, so the
    # quantization step is 448 * 2**-9 = 0.875 and the row holds e2m1 values times 0.875.
    values = [0.5, -6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, 0, 0, 0, 0, 0, 0]
    row = torch.tensor(values) * 0.875
    packed, block_scale, global_scale = quantize_nvfp4_weight(row[None])
    assert float(global_scale) == 2**-9 and float(block_scale.float()) == 448
    assert packed.dtype == torch.uint8 and packed.shape == (1, 8)
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten().tolist()
    assert codes[:10] == [1, 15, 0, 2, 2, 4, 4, 6, 6, 7]


def test_nvfp4_round_trip_error_is_bounded_per_block() -> None:
    weight = torch.randn(32, 128) * 0.03
    weight[3, 16:32] = 0  # an all-zero block
    packed, block_scale, global_scale = quantize_nvfp4_weight(weight)
    assert packed.shape == (32, 64) and block_scale.shape == (32, 8)
    restored = dequantize_nvfp4_weight(packed, block_scale, global_scale)
    step = (block_scale.float() * global_scale.float()).repeat_interleave(16, dim=1)
    assert torch.all((restored - weight).abs() <= step * 1.0 + 1e-6)
    assert torch.all(restored[3, 16:32] == 0)
    with pytest.raises(ValueError, match="divisible by 16"):
        quantize_nvfp4_weight(torch.ones(4, 24))


@pytest.mark.parametrize(("quantization", "expected"), [("fp8", (6, 0)), ("nvfp4", (4, 2))])
def test_apply_replaces_the_middle_block_projections(quantization, expected) -> None:
    transformer = _tiny_transformer()
    counts = apply(transformer.blocks, _scales(), quantization)
    assert (counts["fp8"], counts["nvfp4"]) == expected
    modules = dict(transformer.named_modules())
    for name in projection_names(_LAYERS):
        fp4 = quantization == "nvfp4" and name.split(".", 2)[2] in NVFP4_PROJECTIONS
        assert isinstance(modules[name], Nvfp4Linear if fp4 else Fp8Linear), name
        assert modules[name].bias is not None
    # The first and last three blocks, the embedders and the output projection stay BF16.
    for block in (0, 1, 2, 4, 5, 6):
        for name in PROJECTIONS:
            assert type(modules[f"blocks.{block}.{name}"]) is torch.nn.Linear
    assert type(transformer.blocks[3].attn1.to_out[0]) is torch.nn.Linear
    assert type(transformer.blocks[3].attn2.to_k) is torch.nn.Linear
    assert type(transformer.proj_out) is torch.nn.Linear
    assert type(transformer.condition_embedder.time_proj) is torch.nn.Linear


def test_missing_scale_and_unknown_format_are_errors() -> None:
    scales = _scales()
    del scales["blocks.3.ffn.net.2"]
    with pytest.raises(ValueError, match="missing"):
        apply(_tiny_transformer().blocks, scales, "fp8")
    with pytest.raises(ValueError, match="must be one of"):
        apply(_tiny_transformer().blocks, _scales(), "int8")


def test_quantized_projections_track_the_bf16_ones() -> None:
    transformer = _tiny_transformer()
    hidden = torch.randn(1, 64, 128, dtype=torch.bfloat16)
    linear = transformer.blocks[3].ffn.net[0].proj
    amax = float(hidden.abs().max())
    for kind, minimum in ((Fp8Linear, 0.998), (Nvfp4Linear, 0.98)):
        with torch.no_grad():
            expected = linear(hidden).float()
            actual = kind(linear, amax)(hidden).float()
        cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
        assert float(cosine) > minimum, kind.__name__


def test_unknown_model_config_names_the_calibration_tool() -> None:
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        load_activation_scales("helios-h1-l1-i1")


def test_committed_scales_cover_every_block_projection() -> None:
    path = Path(quantization_module.__file__).with_name(ACTIVATION_SCALES_FILENAME)
    table = json.loads(path.read_text(encoding="utf-8"))
    scales = table[scale_key(_HELIOS_BASE)]
    every = {f"blocks.{block}.{name}" for block in range(40) for name in PROJECTIONS}
    assert set(scales) == every
    assert all(value > 0 for value in scales.values())
    for block in range(40):
        prefix = f"blocks.{block}."
        # q, k and v of the self-attention read the same input.
        assert len({scales[prefix + f"attn1.to_{name}"] for name in "qkv"}) == 1


def test_calibration_clips_and_cli(monkeypatch, tmp_path: Path) -> None:
    assets = [asset for asset, _ in calibrate_fp8_scales.CLIPS]
    assert len(assets) == len(set(assets)) == 4
    assert calibrate_fp8_scales.fetch_clip(assets[0], tmp_path, tmp_path / "local") == (
        tmp_path / "local" / "car_input.mp4"
    )
    maxima = dict.fromkeys(["blocks.0.attn1.to_q", "blocks.0.ffn.net.2"], 44.8)
    seen = {}

    def calibrate(*args):
        seen["args"] = args
        return "helios-test", maxima

    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", calibrate)
    output = tmp_path / "scales.json"
    output.write_text(json.dumps({"other": {"x": 1.0}}))
    calibrate_fp8_scales.main([str(tmp_path), "--output", str(output), "--steps", "2"])
    assert seen["args"] == (tmp_path, None, 2)
    table = json.loads(output.read_text())
    assert table["other"] == {"x": 1.0}
    assert table["helios-test"] == {name: pytest.approx(0.1) for name in maxima}
    maxima["blocks.0.ffn.net.2"] = 0.0
    with pytest.raises(RuntimeError, match="no non-zero"):
        calibrate_fp8_scales.main([str(tmp_path), "--output", str(output)])


def test_read_clip_crops_resizes_and_needs_enough_frames(monkeypatch, tmp_path: Path) -> None:
    import sys

    import numpy as np

    # 5 BGR frames of 100x200: red grows with the frame index, green holds the column index.
    source = []
    for index in range(5):
        frame = np.zeros((100, 200, 3), np.uint8)
        frame[:, :, 1] = np.arange(200, dtype=np.uint8)
        frame[:, :, 2] = 40 * index
        source.append(frame)
    resized = []

    class Capture:
        def __init__(self, path):
            assert path == str(tmp_path / "clip.avi")
            self.frames = list(source)
            self.released = False

        def read(self):
            return (True, self.frames.pop(0)) if self.frames else (False, None)

        def release(self):
            self.released = True

    def resize(frame, size, interpolation):
        assert interpolation == fake.INTER_AREA
        resized.append(frame.copy())
        width, height = size
        rows = np.arange(height) * frame.shape[0] // height
        cols = np.arange(width) * frame.shape[1] // width
        return frame[rows][:, cols]

    def cvt_color(frame, code):
        assert code == fake.COLOR_BGR2RGB
        return np.ascontiguousarray(frame[:, :, ::-1])

    # read_clip only needs OpenCV to decode the clip; this stand-in serves decoded frames.
    fake = SimpleNamespace(
        VideoCapture=Capture,
        resize=resize,
        cvtColor=cvt_color,
        INTER_AREA=3,
        COLOR_BGR2RGB=4,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake)
    path = tmp_path / "clip.avi"
    frames = calibrate_fp8_scales.read_clip(path, frames=4, height=48, width=80)
    assert len(frames) == 4 and all(frame.size == (80, 48) for frame in frames)
    # Center crop of 100x200 to the 80:48 aspect: 100x166 starting at column 17.
    assert len(resized) == 4 and all(crop.shape == (100, 166, 3) for crop in resized)
    assert resized[0][0, 0, 1] == 17 and resized[0][0, -1, 1] == 182
    first, last = np.asarray(frames[0]), np.asarray(frames[3])
    assert first[24, 40, 0] == 0 and last[24, 40, 0] == 120  # red channel after BGR to RGB
    with pytest.raises(ValueError, match="fewer than 9 frames"):
        calibrate_fp8_scales.read_clip(path, frames=9, height=48, width=80)


@pytest.mark.parametrize("quantization", ["int8", "fp8_block"])
def test_build_refuses_other_quantization_formats(quantization) -> None:
    request = SimpleNamespace(
        task="video_text_to_future_video",
        backend="trt",
        precision="bf16",
        dynamic_kv_cache=False,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        quantization=quantization,
        fp32_layers=(),
        mtp_seq_len=None,
    )
    with pytest.raises(ValueError, match="BF16 continuation"):
        model.build(request, writer=None)


def _engine(transformer, tmp_path: Path):
    trt = pytest.importorskip("tensorrt")

    from families.helios.quantization import onnx_translations

    torch.manual_seed(1)
    side = 16
    graph = DenoiserGraph(transformer).eval()
    inputs = (
        torch.randn(1, 16, 9, side, side),
        torch.tensor([500.0]),
        torch.randn(1, 8, 64) * 0.1,
        torch.randn(1, 16, 2, side, side),
        torch.randn(1, 16, 2, side, side),
        torch.randn(1, 16, 16, side, side),
    )
    names = ["latents", "timestep", "context", "short", "mid", "long"]
    with torch.inference_mode():
        expected = graph(*inputs)
    plans = {}

    class Writer:
        def add_bytes(self, name, data):
            plans[name] = bytes(data)

    model._compile(
        graph,
        inputs,
        names,
        ["prediction"],
        "denoiser.plan",
        tmp_path,
        False,
        Writer(),
        onnx_translations(),
    )
    logger = trt.Logger(trt.Logger.WARNING)
    engine = trt.Runtime(logger).deserialize_cuda_engine(plans["denoiser.plan"])
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    context = engine.create_execution_context()
    buffers = {name: tensor.cuda().contiguous() for name, tensor in zip(names, inputs, strict=True)}
    buffers["prediction"] = torch.empty(expected.shape, dtype=torch.float32, device="cuda")
    for name, tensor in buffers.items():
        context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return buffers["prediction"].cpu(), expected, info


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("quantization", ["fp8", "nvfp4"])
def test_tiny_quantized_engine_keeps_fp8_and_fp4_tensors(tmp_path: Path, quantization) -> None:
    if quantization == "nvfp4" and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("NVFP4 needs a Blackwell GPU")
    transformer = _tiny_transformer()
    apply(transformer.blocks, _scales(value=0.05), quantization)
    actual, expected, info = _engine(transformer, tmp_path)
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
    assert float(cosine) > 0.99
    # Tiny GEMMs may pick BF16 tactics after the dequantize on some GPUs; the plan must still
    # carry the low-precision tensors.
    pattern = r'e4m3|"FP8"' if quantization == "fp8" else r'e2m1|"FP4"'
    assert re.search(pattern, info), f"no {quantization} tensor in the plan"
