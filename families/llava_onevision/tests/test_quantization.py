# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLaVA-OneVision FP8 quantization: weight scaling, projection coverage, calibration tool."""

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

from families.llava_onevision import calibrate_fp8_scales, model  # noqa: E402
from families.llava_onevision import quantization as quantization_module  # noqa: E402
from families.llava_onevision.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    LAYER_PROJECTIONS,
    TEXT,
    WEIGHT_SCALE_FLOOR,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)


def _cfg(layers: int = 24, hidden: int = 896):
    """The decoder geometry the FP8 path reads (llava-onevision-qwen2-0.5b-ov-hf)."""
    text = SimpleNamespace(
        hidden_size=hidden,
        num_hidden_layers=layers,
        intermediate_size=4864,
        num_attention_heads=14,
        num_key_value_heads=2,
    )
    return SimpleNamespace(text=text)


def _names(cfg=None) -> set[str]:
    return {f"{name}.weight" for name in projections(cfg or _cfg())}


@pytest.fixture
def scales(monkeypatch):
    table = {name: 0.05 for name in projections(_cfg())}
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: table)
    return table


def test_fp8_weight_scale_is_amax_over_448_in_fp16() -> None:
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == float(np.float16(float(np.abs(weight).max()) / 448.0))
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 0.07 * np.abs(weight).max()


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


def test_every_decoder_projection_is_quantized(scales) -> None:
    ctx = make_quant_context(_names(), _cfg(), "fp8")
    assert len(ctx.input_scales) == 24 * len(LAYER_PROJECTIONS)
    assert ctx.should_quantize(f"{TEXT}.layers.0.self_attn.q_proj")
    assert ctx.should_quantize(f"{TEXT}.layers.23.mlp.down_proj")
    assert not ctx.should_quantize(f"{TEXT}.embed_tokens")
    assert not ctx.should_quantize("multi_modal_projector.linear_1")
    assert not ctx.should_quantize("vision_tower.vision_model.encoder.layers.0.mlp.fc1")


def test_outlier_projection_stays_unquantized(scales) -> None:
    scales[f"{TEXT}.layers.2.mlp.down_proj"] = None
    ctx = make_quant_context(_names(), _cfg(), "fp8")
    assert not ctx.should_quantize(f"{TEXT}.layers.2.mlp.down_proj")
    assert ctx.should_quantize(f"{TEXT}.layers.2.mlp.up_proj")


def test_projection_without_an_entry_is_an_error(scales) -> None:
    del scales[f"{TEXT}.layers.0.self_attn.k_proj"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(_names(), _cfg(), "fp8")


def test_entry_without_a_projection_is_an_error(scales) -> None:
    scales[f"{TEXT}.layers.24.self_attn.k_proj"] = 0.05
    with pytest.raises(ValueError, match="without a projection"):
        make_quant_context(_names(), _cfg(), "fp8")


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
def test_non_positive_scale_is_an_error(scales, value) -> None:
    scales[f"{TEXT}.layers.0.mlp.gate_proj"] = value
    with pytest.raises(ValueError, match="positive"):
        make_quant_context(_names(), _cfg(), "fp8")


def test_missing_checkpoint_weight_is_an_error(scales) -> None:
    names = _names() - {f"{TEXT}.layers.5.mlp.up_proj.weight"}
    with pytest.raises(ValueError, match="no language_model.model.layers.5.mlp.up_proj.weight"):
        make_quant_context(names, _cfg(), "fp8")


def test_already_quantized_checkpoint_is_rejected(scales) -> None:
    names = _names() | {f"{TEXT}.layers.0.self_attn.q_proj.weight_scale"}
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(names, _cfg(), "fp8")


def test_unsupported_format_and_unknown_config_are_refused(scales, monkeypatch) -> None:
    with pytest.raises(NotImplementedError, match="nvfp4"):
        make_quant_context(_names(), _cfg(), "nvfp4")
    monkeypatch.undo()
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        make_quant_context(_names(_cfg(hidden=512)), _cfg(hidden=512), "fp8")


def test_scale_key_comes_from_the_config() -> None:
    assert scale_key(_cfg()) == "llava_onevision-h896-l24-i4864-n14-kv2"


def test_committed_scales_cover_every_projection() -> None:
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert table
    for key, values in table.items():
        match = re.fullmatch(r"llava_onevision-h(\d+)-l(\d+)-i(\d+)-n(\d+)-kv(\d+)", key)
        assert match, key
        layers = int(match.group(2))
        assert set(values) == set(projections(_cfg(layers=layers))), key
        finite = [v for v in values.values() if v is not None]
        assert all(np.isfinite(v) and v > 0 for v in finite), key
        assert len(finite) >= 0.9 * len(values), f"{key}: too many projections left unquantized"


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    name = calibrate_fp8_scales.projection_name
    assert name("model.language_model.layers.3.mlp.down_proj") == f"{TEXT}.layers.3.mlp.down_proj"
    assert (
        name("language_model.model.layers.0.self_attn.o_proj")
        == f"{TEXT}.layers.0.self_attn.o_proj"
    )
    assert name("model.language_model.embed_tokens") is None
    assert name("lm_head") is None
    assert name("model.multi_modal_projector.linear_1") is None
    assert name("model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj") is None


def test_calibration_tool_marks_outliers_against_the_median_of_their_kind() -> None:
    table = {name: 0.01 for name in projections(_cfg())}
    table[f"{TEXT}.layers.5.mlp.down_proj"] = 0.5
    table[f"{TEXT}.layers.5.mlp.up_proj"] = 0.15
    marked = calibrate_fp8_scales.mark_outliers(table)
    assert marked[f"{TEXT}.layers.5.mlp.down_proj"] is None
    assert marked[f"{TEXT}.layers.5.mlp.up_proj"] == 0.15
    assert sum(v is None for v in marked.values()) == 1


def test_calibration_tool_cli(monkeypatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr(
        "sys.argv",
        ["calibrate", "calibrate", "--model-dir", str(tmp_path), "--images", str(tmp_path)],
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path, tmp_path, 64, 32)]


def test_build_refuses_other_quantization_formats(tmp_path: Path) -> None:
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "b",
        family="llava_onevision",
        task="images_text_to_text",
        precision="fp16",
        quantization="nvfp4",
    )
    with pytest.raises(NotImplementedError, match="supports quantization fp8 or none"):
        model.build(request, None)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("bias", [False, True], ids=["no_bias", "bias"])
def test_fp8_linear_tracks_the_fp16_linear(bias) -> None:
    """One FP8 projection, built alone, against the same projection as an FP16 GEMM."""
    torch = pytest.importorskip("torch")
    from families.llava_onevision.graph import _Graph

    rng = np.random.default_rng(3)
    weights = {
        "p.weight": rng.normal(0.0, 0.05, (64, 128)).astype(np.float16),
        "p.bias": rng.normal(0.0, 0.05, (64,)).astype(np.float16),
    }
    rows = rng.normal(0.0, 1.0, (32, 128)).astype(np.float32)
    ctx = quantization_module.LlavaOnevisionQuantContext({"p": float(np.abs(rows).max()) / 448.0})
    outputs = []
    for quantized in (False, True):
        g = _Graph(verbose=False, quant=ctx if quantized else None)
        source = g.network.add_input("rows", trt.float32, rows.shape)
        g.output(g.linear(g.cast(source, trt.float16), weights, "p", bias), "out", trt.float32)
        plan = g.builder.build_serialized_network(g.network, g.config)
        assert plan is not None
        engine = trt.Runtime(g.logger).deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        inp = torch.from_numpy(rows).cuda()
        out = torch.empty((32, 64), device="cuda")
        context.set_tensor_address("rows", inp.data_ptr())
        context.set_tensor_address("out", out.data_ptr())
        context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs.append(out.flatten())
    assert torch.isfinite(outputs[1]).all()
    cosine = torch.nn.functional.cosine_similarity(outputs[0], outputs[1], dim=0).item()
    assert cosine > 0.99, cosine
