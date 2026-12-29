# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the LongCat-Video-Avatar DiT (no GPU needed)."""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.longcat_video_avatar import calibrate_fp8_scales as calib
from families.longcat_video_avatar import quantization as q
from families.longcat_video_avatar.model import build
from families.longcat_video_avatar.tests.test_e2e import _REFERENCE_SCRIPT
from tensorrt_model_connect import BuildRequest

FAMILY_DIR = Path(__file__).resolve().parents[1]
# LongCat-Video-Avatar 1.6: hidden size 4096, 48 blocks, SwiGLU size 11008.
SHIPPED_KEY = q.scale_key(4096, 48, 11008)


def _table() -> dict:
    return json.loads((FAMILY_DIR / q.ACTIVATION_SCALES_FILENAME).read_text(encoding="utf-8"))


def _context(**kwargs):
    args = {"hidden_size": 4096, "depth": 48, "ffn_dim": 11008, "has_weight": lambda name: True}
    args.update(kwargs)
    return q.make_quant_context("fp8", **args)


def test_fp8_weight_scale_and_round_trip() -> None:
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((32, 48)).astype(np.float32)
    weight[3, 7] = -5.0
    packed, scale = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(5.0 / 448.0)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert restored[3, 7] == pytest.approx(-5.0)
    # e4m3 keeps 3 mantissa bits: relative error at most 2^-4 for normal values.
    normal = np.abs(weight) > 2.0**-6 * scale
    assert np.all(np.abs(restored - weight)[normal] <= np.abs(weight)[normal] / 16 + 1e-7)


def test_fp8_weight_rejects_zero_and_non_finite() -> None:
    with pytest.raises(ValueError, match="amax"):
        q.quantize_fp8_weight(np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="amax"):
        q.quantize_fp8_weight(np.full((4, 4), np.inf, dtype=np.float32))


def test_shipped_scales_match_the_recipe() -> None:
    table = _table()
    assert sorted(table) == [SHIPPED_KEY]
    scales = table[SHIPPED_KEY]
    assert set(scales) == set(q.quantized_names(48))
    assert len(scales) == 48 * 5
    assert all(np.isfinite(v) and v > 0 for v in scales.values())


def test_recipe_keeps_heavy_tailed_and_small_projections_unquantized() -> None:
    ctx = _context()
    assert len(ctx.scales) == 240
    for stem in q.FP8_PROJECTIONS:
        assert ctx.should_quantize(f"blocks.47.{stem}")
    for stem in (
        "ffn.w2",
        "attn.proj",
        "cross_attn.kv_linear",
        "cross_attn.proj",
        "audio_cross_attn.kv_linear",
        "audio_cross_attn.proj",
        "adaLN_modulation.1",
    ):
        assert not ctx.should_quantize(f"blocks.0.{stem}")


def test_quant_context_validation(monkeypatch) -> None:
    with pytest.raises(NotImplementedError, match="no calibrated FP8 activation scales"):
        _context(hidden_size=1024, depth=4, ffn_dim=2816)
    with pytest.raises(ValueError, match="checkpoint has no weight"):
        _context(has_weight=lambda name: False)
    with pytest.raises(NotImplementedError, match="supports quantization"):
        q.make_quant_context(
            "nvfp4", hidden_size=4096, depth=48, ffn_dim=11008, has_weight=lambda name: True
        )

    good = dict(_table()[SHIPPED_KEY])
    for bad, match in (
        (None, r"blocks\.5\.ffn\.w3 has no activation scale"),
        (0.0, "finite and positive"),
        (float("nan"), "finite and positive"),
        (-1.0, "finite and positive"),
        (True, "must be a number"),
    ):
        scales = dict(good)
        if bad is None:
            del scales["blocks.5.ffn.w3"]
        else:
            scales["blocks.5.ffn.w3"] = bad
        monkeypatch.setattr(q, "load_activation_scales", lambda *a, s=scales: s)
        with pytest.raises(ValueError, match=match):
            _context()


def test_build_rejects_unsupported_quantization(tmp_path: Path) -> None:
    for quantization in ("nvfp4", "int8"):
        req = BuildRequest(
            model_dir=tmp_path,
            output_path=tmp_path / "out.bundle",
            family="longcat_video_avatar",
            task="audio_image_text_to_video",
            precision="bf16",
            quantization=quantization,
        )
        with pytest.raises(NotImplementedError, match="does not support quantization"):
            build(req, writer=None)


def test_calibration_recorder_and_scale_math() -> None:
    script = calib.instrumented_reference_script(_REFERENCE_SCRIPT)
    assert script.count("_CALIBRATION_MAXIMA = {}") == 1
    assert script.index("_CALIBRATION_MAXIMA") < script.index("# Official 8-step distilled")
    compile(script, "reference", "exec")
    with pytest.raises(ValueError, match="layout changed"):
        calib.instrumented_reference_script("print('no projection helper')")

    kept = calib.block_projection_maxima(
        {"blocks.3.ffn.w2": 2.0, "audio_proj.proj1": 9.0, "blocks.0.attn.qkv": 1.5}
    )
    assert kept == {"blocks.3.ffn.w2": 2.0, "blocks.0.attn.qkv": 1.5}
    assert calib.recipe_maxima(kept) == {"blocks.0.attn.qkv": 1.5}
    merged = calib.merge_maxima({"a": 1.0, "b": 4.0}, {"a": 3.0, "c": 2.0})
    assert merged == {"a": 3.0, "b": 4.0, "c": 2.0}
    assert calib.scales_from_maxima({"a": 448.0}) == {"a": 1.0}
    with pytest.raises(ValueError, match="no finite positive"):
        calib.scales_from_maxima({"a": 0.0})
    assert calib.PROFILE["video_num_frames"] == 93


def test_tiny_fp8_projection_engine() -> None:
    """A [1, 4, 32] x [16, 32] projection through ``AvatarQuantContext`` on TensorRT."""
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from families.longcat_video_avatar.graph import Graph

    rng = np.random.default_rng(3)
    weight = rng.standard_normal((16, 32)).astype(np.float32) * 0.1
    x = rng.standard_normal((1, 4, 32)).astype(np.float32)
    ctx = q.AvatarQuantContext(scales={"blocks.0.ffn.w1": float(np.abs(x).max()) / 448.0})
    g = Graph(None, trt.Logger(trt.Logger.ERROR), opt_level=0)
    g.quant = ctx
    inp = g.add_input("x", trt.bfloat16, (1, 4, 32))
    g.mark_output(ctx.linear(g, inp, weight, "blocks.0.ffn.w1"), "y", trt.float32)

    import io

    buf = io.BytesIO()
    g.build_to_stream(buf)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(buf.getvalue())
    context = engine.create_execution_context()
    x_t = torch.from_numpy(x).to(torch.bfloat16).cuda()
    y_t = torch.empty((1, 4, 16), dtype=torch.float32, device="cuda")
    context.set_tensor_address("x", x_t.data_ptr())
    context.set_tensor_address("y", y_t.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    expected = x_t.float().cpu().numpy() @ weight.T
    got = y_t.cpu().numpy()
    assert np.all(np.isfinite(got))
    rel = np.linalg.norm(got - expected) / np.linalg.norm(expected)
    assert rel < 0.08
