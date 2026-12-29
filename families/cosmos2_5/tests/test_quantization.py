# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Cosmos Transfer2.5 denoiser: recipe, scales, rejected inputs,
tiny engines."""

import json
import statistics
from dataclasses import replace
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.cosmos2_5 import calibrate_fp8_scales, quantization
from families.cosmos2_5.quantization import (
    ACTIVATION_SCALES_FILENAME,
    CONTROL_BLOCKS,
    IDENTITY_TENSORS,
    RECIPE,
    SCALE_KEY,
    TRANSFORMER_BLOCKS,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    bf16_to_float32,
    denoiser_quantization,
    kind,
    projections,
    quantize_fp8_weight,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
BLOCKS = TRANSFORMER_BLOCKS + CONTROL_BLOCKS


def _bf16_bits(values):
    """Raw BF16 storage of float32 values (round to nearest even)."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


class _Handle:
    """A ``safetensors`` handle with the identity tensor and optional extra tensors."""

    def __init__(self, role, identity, extra=()):
        torch = pytest.importorskip("torch")
        values = np.zeros(1024, np.float32)
        values[:8] = identity
        bits = torch.from_numpy(_bf16_bits(values).view(np.int16))
        self.tensors = {IDENTITY_TENSORS[role]: bits.view(torch.bfloat16)}
        for name in extra:
            self.tensors[name] = torch.ones(1)

    def keys(self):
        return list(self.tensors)

    def get_tensor(self, name):
        return self.tensors[name]


def _handles(transformer=None, controlnet=None, extra=()):
    identity = SCALES[SCALE_KEY]["identity"]
    return (
        _Handle(
            "transformer", identity["transformer"] if transformer is None else transformer, extra
        ),
        _Handle("controlnet", identity["controlnet"] if controlnet is None else controlnet),
    )


def test_bf16_storage_round_trips_through_float32():
    values = np.asarray([0.0, 1.0, -2.5, 3.140625, 1e-3], np.float32)
    restored = bf16_to_float32(_bf16_bits(values))
    np.testing.assert_allclose(restored, values, rtol=2**-8)
    assert restored.dtype == np.float32


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale * 2**-9)


def test_fp8_weight_scale_has_a_floor_and_rejects_nonfinite_weights():
    packed, scale = quantize_fp8_weight(np.zeros((4, 16), np.float32))
    assert scale == WEIGHT_SCALE_FLOOR > 0 and not packed.any()
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_recipe_projection_of_the_published_model():
    assert list(SCALES) == [SCALE_KEY] == ["cosmos2_5-h2048-l28-c4"]
    identity = SCALES[SCALE_KEY]["identity"]
    assert set(identity) == {"transformer", "controlnet"}
    for values in identity.values():
        assert len(values) == 8 and all(float(np.float32(value)) == value for value in values)
    assert identity["transformer"] != identity["controlnet"]
    entry = SCALES[SCALE_KEY]["scales"]
    assert set(entry) == set(projections())
    for stem in RECIPE:
        values = [v for name, v in entry.items() if name.endswith("." + stem)]
        assert len(values) == BLOCKS
        assert all(v is None or (np.isfinite(v) and v > 0) for v in values)
        finite = [v for v in values if v is not None]
        assert max(finite) < quantization.OUTLIER_RATIO * statistics.median(finite)


def test_recipe_quantizes_every_listed_projection_and_nothing_else():
    recipe = denoiser_quantization(*_handles(), "fp8")
    expected = {k: v for k, v in SCALES[SCALE_KEY]["scales"].items() if v is not None}
    assert recipe.input_scales == expected
    for block in ("transformer_blocks.0", "transformer_blocks.27", "control_blocks.3"):
        for stem in RECIPE:
            name = f"{block}.{stem}"
            assert recipe.quantized(name) == (SCALES[SCALE_KEY]["scales"][name] is not None)
    for name in (
        "transformer_blocks.5.attn1.to_out.0",
        "transformer_blocks.5.attn2.to_out.0",
        "transformer_blocks.5.attn2.to_k",
        "transformer_blocks.5.attn2.to_v",
        "transformer_blocks.5.attn2.v_img",
        "transformer_blocks.5.norm1.linear_1",
        "transformer_blocks.5.norm1.linear_2",
        "control_blocks.0.before_proj",
        "control_blocks.2.after_proj",
        "patch_embed.proj",
        "patch_embed_base.proj",
        "time_embed.t_embedder.linear_1",
        "crossattn_proj.0",
        "norm_out.linear_1",
        "proj_out",
    ):
        assert not recipe.quantized(name)


def test_outlier_rule_and_missing_calibration():
    names = projections()
    amax = {name: 10.0 for name in names}
    first = f"transformer_blocks.3.{RECIPE[0]}"
    amax[first] = 201.0
    amax[f"transformer_blocks.4.{RECIPE[0]}"] = 199.0
    scales = calibrate_fp8_scales.scales_from_amax(amax, names)
    assert scales[first] is None
    assert scales[f"transformer_blocks.4.{RECIPE[0]}"] == pytest.approx(199.0 / 448)
    assert sum(value is None for value in scales.values()) == 1
    assert kind(first) == kind(f"transformer_blocks.20.{RECIPE[0]}")
    assert kind(first) != kind(f"control_blocks.1.{RECIPE[0]}")
    del amax[first]
    with pytest.raises(RuntimeError, match="no input"):
        calibrate_fp8_scales.scales_from_amax(amax, names)


def test_calibration_clips_and_cli(tmp_path):
    clips = calibrate_fp8_scales.CLIPS
    assert len(clips) == len({asset for asset, _ in clips}) >= 6
    # The E2E clip stays out of the calibration data.
    assert not any("robot_input" in asset for asset, _ in clips)
    assert calibrate_fp8_scales.fetch_clip(clips[0][0], tmp_path, tmp_path / "local") == (
        tmp_path / "local" / "car_input.mp4"
    )
    with pytest.raises(SystemExit):
        calibrate_fp8_scales.main([])


def test_calibration_reads_and_resizes_clips_like_the_runtime(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for index in range(5):
        writer.write(np.full((48, 64, 3), 40 * index, np.uint8))
    writer.release()
    frames = calibrate_fp8_scales.read_clip(path, frames=4, height=16, width=32)
    assert frames.shape == (4, 16, 32, 3) and frames.dtype == np.uint8
    controls = calibrate_fp8_scales.edge_controls(frames)
    assert len(controls) == 4 and controls[0].size == (32, 16) and controls[0].mode == "RGB"
    with pytest.raises(ValueError, match="fewer than 9 frames"):
        calibrate_fp8_scales.read_clip(path, frames=9, height=16, width=32)


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    name = f"transformer_blocks.3.{RECIPE[0]}"
    for broken, error in (
        (lambda entry: entry.pop(name), "no entry"),
        (lambda entry: entry.update({name: 0.0}), "positive"),
        (lambda entry: entry.update({name: float("nan")}), "positive"),
        (lambda entry: entry.update({name: True}), "positive"),
        (lambda entry: entry.update({name: "0.1"}), "positive"),
    ):
        entry = dict(SCALES[SCALE_KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda *_, e=entry: e)
        with pytest.raises(ValueError, match=error):
            denoiser_quantization(*_handles(), "fp8")
    entry = dict(SCALES[SCALE_KEY]["scales"])
    entry[name] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: entry)
    assert not denoiser_quantization(*_handles(), "fp8").quantized(name)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: {})
    with pytest.raises(ValueError, match="no entry"):
        denoiser_quantization(*_handles(), "fp8")


def test_other_checkpoints_and_formats_are_rejected():
    identity = list(SCALES[SCALE_KEY]["identity"]["controlnet"])
    identity[2] += 0.25
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        denoiser_quantization(*_handles(controlnet=identity), "fp8")
    with pytest.raises(ValueError, match="already quantized"):
        denoiser_quantization(
            *_handles(extra=["transformer_blocks.0.ff.net.2.weight_scale"]), "fp8"
        )
    for unsupported in ("int4", "int8", "nvfp4"):
        with pytest.raises(ValueError, match="quantization"):
            denoiser_quantization(*_handles(), unsupported)


def _request():
    from tensorrt_model_connect.build import BuildRequest

    return BuildRequest(
        model_dir=Path("missing"),
        output_path=Path("missing/test.bundle"),
        family="cosmos2_5",
        task="video_text_to_video_edit",
        precision="bf16",
        image_height=704,
        image_width=960,
        video_num_frames=93,
    )


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"quantization": "int8"}, "none or fp8"),
        ({"quantization": "nvfp4"}, "none or fp8"),
        ({"quantization": "fp8", "precision": "fp16"}, "bf16"),
        # The compact profile computes in FP32 and stays unquantized.
        (
            {"quantization": "fp8", "image_height": 256, "image_width": 448, "video_num_frames": 9},
            "BF16 profile",
        ),
    ],
)
def test_build_rejects_unsupported_quantized_requests_before_io(overrides, error):
    from families.cosmos2_5 import model

    with pytest.raises(ValueError, match=error):
        model.build(replace(_request(), **overrides), None)


def test_denoiser_refuses_quantized_fp32_compute():
    from families.cosmos2_5 import denoiser

    layout = denoiser.LatentLayout(3, 88, 120)
    with pytest.raises(ValueError, match="BF16 profile"):
        denoiser.build_denoiser(
            Path("t"), Path("c"), layout, verbose=False, fp32_compute=True, quantization="fp8"
        )


def _run_tiny_linear(trt, torch, quant, name, x, weight):
    from families.cosmos2_5.denoiser import _Graph

    builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    graph = _Graph(trt, network, quant=quant)
    source = network.add_input("x", trt.float32, x.shape)
    y = graph.linear(graph.compute(source), _Weights({f"{name}.weight": weight}), name)
    assert y.dtype == trt.bfloat16
    result = graph.fp32(y)
    result.name = "result"
    network.mark_output(result)
    layers = [network.get_layer(i).type for i in range(network.num_layers)]
    quant.configure(config)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    source_tensor = torch.from_numpy(x).cuda()
    output = torch.empty((x.shape[0], weight.shape[0]), device="cuda", dtype=torch.float32)
    context.set_tensor_address("x", source_tensor.data_ptr())
    context.set_tensor_address("result", output.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    actual = output.cpu().numpy()
    assert np.isfinite(actual).all()
    expected = x @ bf16_to_float32(_bf16_bits(weight)).T
    return layers, np.linalg.norm(actual - expected) / np.linalg.norm(expected)


class _Weights:
    """A ``safetensors`` handle serving BF16 torch tensors."""

    def __init__(self, tensors):
        import torch

        self.tensors = {
            key: torch.from_numpy(_bf16_bits(value).view(np.int16)).view(torch.bfloat16)
            for key, value in tensors.items()
        }

    def get_tensor(self, key):
        return self.tensors[key]


def _tiny_problem():
    rng = np.random.default_rng(1)
    weight = (rng.standard_normal((64, 32)) * 0.05).astype(np.float32)
    x = rng.standard_normal((16, 32)).astype(np.float32)
    return x, weight


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_linear_engine_matches_the_bf16_product():
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    x, weight = _tiny_problem()
    name = "transformer_blocks.0.ff.net.2"
    quant = QuantContext({name: float(np.abs(x).max()) / 448})
    layers, relative = _run_tiny_linear(trt, torch, quant, name, x, weight)
    assert layers.count(trt.LayerType.QUANTIZE) == 1
    assert layers.count(trt.LayerType.DEQUANTIZE) == 2
    assert relative < 0.05


@pytest.mark.gpu
@pytest.mark.trt
def test_unquantized_projection_keeps_the_bf16_path():
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    x, weight = _tiny_problem()
    quant = QuantContext({"transformer_blocks.0.ff.net.2": 0.01})
    layers, relative = _run_tiny_linear(
        trt, torch, quant, "transformer_blocks.0.attn1.to_out.0", x, weight
    )
    assert trt.LayerType.QUANTIZE not in layers and trt.LayerType.DEQUANTIZE not in layers
    assert relative < 0.01
