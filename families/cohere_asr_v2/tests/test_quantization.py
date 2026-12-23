# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cohere ASR v2 FP8 quantization: weight scaling, projection coverage, calibration tool."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from tensorrt_model_connect import BuildRequest  # noqa: E402

from families.cohere_asr_v2 import calibrate_fp8_scales, model  # noqa: E402
from families.cohere_asr_v2 import quantization as quantization_module  # noqa: E402
from families.cohere_asr_v2.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    DECODER_PROJECTIONS,
    ENCODER_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    in_work_type,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)

_DEC = "transf_decoder._decoder.layers"


def _spec(enc_layers: int = 48, dec_layers: int = 8, enc_hidden: int = 1280):
    """The geometry the FP8 path reads (cohere-transcribe-2.0)."""
    encoder = SimpleNamespace(
        hidden_size=enc_hidden, num_hidden_layers=enc_layers, intermediate_size=3840
    )
    decoder = SimpleNamespace(
        hidden_size=1024, num_hidden_layers=dec_layers, intermediate_size=3072
    )
    return SimpleNamespace(encoder=encoder, decoder=decoder)


def _names(spec=None) -> set[str]:
    return {f"{name}.weight" for name in projections(spec or _spec())}


@pytest.fixture
def scales(monkeypatch):
    table = {name: 0.05 for name in projections(_spec())}
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _spec: table)
    return table


def test_fp8_weight_scale_is_amax_over_448_in_the_work_type() -> None:
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    for dtype in (trt.float32, trt.bfloat16):
        packed, scale = quantize_fp8_weight(weight, dtype)
        assert scale == in_work_type(float(np.abs(weight).max()) / 448.0, dtype)
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        assert np.abs(restored - weight).max() <= 0.07 * np.abs(weight).max()


def test_fp8_weight_accepts_bf16_checkpoint_arrays() -> None:
    weight = np.random.default_rng(2).normal(0.0, 0.1, (8, 16)).astype(ml_dtypes.bfloat16)
    packed, scale = quantize_fp8_weight(weight, trt.bfloat16)
    assert packed.dtype == np.uint8 and packed.shape == (8, 16)
    assert scale > 0


def test_fp8_weight_scale_has_a_floor() -> None:
    """A zero or near-zero weight gets the floor scale, never 0 (which would make 0/0 = NaN)."""
    for weight in (np.zeros((4, 4), np.float32), np.full((4, 4), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        assert np.isfinite(restored).all()


def test_fp8_weight_rejects_non_finite() -> None:
    weight = np.ones((4, 4), np.float32)
    weight[0, 0] = np.inf
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(weight)


def test_every_encoder_and_decoder_projection_is_quantized(scales) -> None:
    ctx = make_quant_context(_names(), _spec(), "fp8")
    assert len(ctx.input_scales) == 48 * len(ENCODER_PROJECTIONS) + 8 * len(DECODER_PROJECTIONS)
    assert ctx.should_quantize("encoder.layers.0.feed_forward1.gate_proj")
    assert ctx.should_quantize("encoder.layers.47.conv.pointwise_conv2")
    assert ctx.should_quantize("encoder.layers.3.self_attn.linear_out")
    assert ctx.should_quantize(f"{_DEC}.7.cross_attention.k_proj")
    assert ctx.should_quantize(f"{_DEC}.0.ffn.down_proj")
    for name in (
        None,
        "encoder.pre_encode.out",
        "encoder.layers.0.conv.depthwise_conv",
        "transf_decoder._decoder.encoder_bridge",
        "transf_decoder._decoder.embedding.token_embedding",
    ):
        assert not ctx.should_quantize(name)


def test_outlier_projection_stays_unquantized(scales) -> None:
    scales["encoder.layers.3.feed_forward2.down_proj"] = None
    ctx = make_quant_context(_names(), _spec(), "fp8")
    assert not ctx.should_quantize("encoder.layers.3.feed_forward2.down_proj")
    assert ctx.should_quantize("encoder.layers.3.feed_forward1.down_proj")


def test_projection_without_an_entry_is_an_error(scales) -> None:
    del scales[f"{_DEC}.0.self_attention.k_proj"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(_names(), _spec(), "fp8")


def test_entry_without_a_projection_is_an_error(scales) -> None:
    scales["encoder.layers.48.self_attn.linear_k"] = 0.05
    with pytest.raises(ValueError, match="without a projection"):
        make_quant_context(_names(), _spec(), "fp8")


def test_checkpoint_without_the_weight_is_an_error(scales) -> None:
    names = _names() - {"encoder.layers.5.conv.pointwise_conv1.weight"}
    with pytest.raises(ValueError, match="has no encoder.layers.5.conv.pointwise_conv1.weight"):
        make_quant_context(names, _spec(), "fp8")


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
def test_non_positive_scale_is_an_error(scales, value) -> None:
    scales["encoder.layers.0.conv.pointwise_conv1"] = value
    with pytest.raises(ValueError, match="positive"):
        make_quant_context(_names(), _spec(), "fp8")


def test_already_quantized_checkpoint_is_rejected(scales) -> None:
    names = _names() | {"encoder.layers.0.self_attn.linear_q.weight_scale"}
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(names, _spec(), "fp8")


def test_unsupported_format_and_unknown_config_are_refused(scales, monkeypatch) -> None:
    with pytest.raises(NotImplementedError, match="nvfp4"):
        make_quant_context(_names(), _spec(), "nvfp4")
    monkeypatch.undo()
    other = _spec(enc_hidden=512)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        make_quant_context(_names(other), other, "fp8")


def test_scale_key_comes_from_the_config() -> None:
    assert scale_key(_spec()) == "cohere_asr_v2-eh1280-el48-ei3840-dh1024-dl8-di3072"


def test_committed_scales_cover_every_projection() -> None:
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert table
    for key, values in table.items():
        match = re.fullmatch(r"cohere_asr_v2-eh(\d+)-el(\d+)-ei(\d+)-dh(\d+)-dl(\d+)-di(\d+)", key)
        assert match, key
        spec = _spec(enc_layers=int(match.group(2)), dec_layers=int(match.group(5)))
        assert set(values) == set(projections(spec)), key
        finite = [v for v in values.values() if v is not None]
        assert all(np.isfinite(v) and v > 0 for v in finite), key
        assert len(finite) >= 0.9 * len(values), f"{key}: too many projections left unquantized"


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    name = calibrate_fp8_scales.projection_name
    assert (
        name("model.encoder.layers.3.feed_forward1.down_proj")
        == "encoder.layers.3.feed_forward1.down_proj"
    )
    assert name("model.encoder.layers.0.self_attn.q_proj") == "encoder.layers.0.self_attn.linear_q"
    assert (
        name("model.encoder.layers.0.self_attn.o_proj") == "encoder.layers.0.self_attn.linear_out"
    )
    assert name("model.encoder.layers.2.conv.pointwise_conv1") == (
        "encoder.layers.2.conv.pointwise_conv1"
    )
    assert name("model.decoder.layers.1.self_attn.o_proj") == f"{_DEC}.1.self_attention.o_proj"
    assert name("model.decoder.layers.7.encoder_attn.k_proj") == f"{_DEC}.7.cross_attention.k_proj"
    assert name("model.decoder.layers.0.mlp.up_proj") == f"{_DEC}.0.ffn.up_proj"
    for skipped in (
        "model.encoder.layers.0.conv.depthwise_conv",
        "model.encoder.subsampler.linear",
        "model.multi_modal_projector.linear",
        "proj_out",
        "model.encoder.layers.0.self_attn.q_proj.extra",
    ):
        assert name(skipped) is None
    # Every quantized projection of one block and one layer has a Transformers module.
    hf_names = [
        f"model.encoder.layers.0.{stem}"
        for stem in (
            "feed_forward1.gate_proj",
            "feed_forward1.up_proj",
            "feed_forward1.down_proj",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "conv.pointwise_conv1",
            "conv.pointwise_conv2",
            "feed_forward2.gate_proj",
            "feed_forward2.up_proj",
            "feed_forward2.down_proj",
        )
    ] + [
        f"model.decoder.layers.0.{stem}"
        for stem in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "encoder_attn.q_proj",
            "encoder_attn.k_proj",
            "encoder_attn.v_proj",
            "encoder_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
    ]
    mapped = {name(h) for h in hf_names}
    assert mapped == set(projections(_spec(enc_layers=1, dec_layers=1)))


def test_calibration_tool_marks_outliers_against_the_median_of_their_kind() -> None:
    table = {name: 0.01 for name in projections(_spec())}
    table["encoder.layers.5.feed_forward2.down_proj"] = 0.5
    table["encoder.layers.5.feed_forward1.down_proj"] = 0.15
    table[f"{_DEC}.2.ffn.down_proj"] = 0.5
    marked = calibrate_fp8_scales.mark_outliers(table)
    assert marked["encoder.layers.5.feed_forward2.down_proj"] is None
    assert marked["encoder.layers.5.feed_forward1.down_proj"] == 0.15
    assert marked[f"{_DEC}.2.ffn.down_proj"] is None
    assert sum(v is None for v in marked.values()) == 2


def test_calibration_tool_cli(monkeypatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr("sys.argv", ["calibrate", "calibrate", "--model-dir", str(tmp_path)])
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path, 128)]


def test_build_refuses_other_quantization_formats(tmp_path: Path) -> None:
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "b",
        family="cohere_asr_v2",
        task="speech_transcription",
        precision="bf16",
        quantization="nvfp4",
    )
    with pytest.raises(NotImplementedError, match="supports quantization fp8 or none"):
        model.build(request, None)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("dtype", [trt.bfloat16, trt.float32], ids=["bf16", "fp32"])
def test_fp8_linear_tracks_the_unquantized_linear(dtype) -> None:
    """One FP8 projection with a bias, built alone, against the same projection unquantized."""
    torch = pytest.importorskip("torch")
    from families.cohere_asr_v2.trt_ops import cast, create_graph, linear

    rng = np.random.default_rng(3)
    weight = rng.normal(0.0, 0.05, (64, 128)).astype(np.float32)
    bias = rng.normal(0.0, 0.05, (64,)).astype(np.float32)
    rows = rng.normal(0.0, 1.0, (1, 32, 128)).astype(np.float32)
    ctx = quantization_module.CohereAsrV2QuantContext({"p": float(np.abs(rows).max()) / 448.0})
    outputs = []
    for quant in (None, ctx):
        graph = create_graph(
            verbose=False,
            workspace_bytes=1 << 28,
            optimization_level=3,
            compute=dtype,
            quant=quant,
        )
        source = graph.network.add_input("rows", trt.float32, rows.shape)
        y = cast(
            graph, linear(graph, cast(graph, source, dtype), weight, bias, name="p"), trt.float32
        )
        y.name = "out"
        graph.network.mark_output(y)
        plan = graph.builder.build_serialized_network(graph.network, graph.config)
        assert plan is not None
        engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        inp = torch.from_numpy(rows).cuda()
        out = torch.empty((1, 32, 64), device="cuda")
        context.set_tensor_address("rows", inp.data_ptr())
        context.set_tensor_address("out", out.data_ptr())
        context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs.append(out.flatten())
    assert torch.isfinite(outputs[1]).all()
    cosine = torch.nn.functional.cosine_similarity(outputs[0], outputs[1], dim=0).item()
    assert cosine > 0.99, cosine
