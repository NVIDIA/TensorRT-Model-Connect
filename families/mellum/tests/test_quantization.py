# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mellum FP8 expert quantization: weights, scales, recipe, build contract and a tiny engine."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")
torch = pytest.importorskip("torch")

from .. import calibrate_fp8_scales, model, quantization  # noqa: E402
from ..quantization import (  # noqa: E402
    FP8_E4M3_MAX,
    calibrate_mellum_fp8,
    load_activation_scales,
    quantize_fp8_stack,
    scale_key,
    scale_name,
)
from .test_engine import _decode, checkpoint  # noqa: E402, F401

SCALES = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
MANIFEST = Path(__file__).parent / "manifests" / "mellum2.1-12b-thinking-fp8.json"
LENGTH = 16


def _config(directory: Path) -> dict:
    return json.loads((directory / "config.json").read_text())


def _tiny_scales(cfg: dict, weights: dict, tmp_path: Path) -> Path:
    # Above the largest expert inputs of the random tiny model, so nothing is clipped.
    scales = {scale_name(layer): 8.0 / FP8_E4M3_MAX for layer in range(cfg["num_hidden_layers"])}
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({scale_key(cfg, weights["model.norm.weight"]): scales}))
    return path


def test_fp8_stack_scale_and_grid():
    rng = np.random.default_rng(1)
    stack = rng.standard_normal((3, 32, 64)).astype(np.float32)
    grid, scale = quantize_fp8_stack(stack)
    assert scale == pytest.approx(np.abs(stack).max() / FP8_E4M3_MAX)
    assert grid.dtype == np.float16 and grid.shape == stack.shape
    assert np.abs(grid).max() == FP8_E4M3_MAX
    # Every value is an exact e4m3 value.
    exact = torch.from_numpy(grid.astype(np.float32)).to(torch.float8_e4m3fn).float().numpy()
    np.testing.assert_array_equal(exact, grid.astype(np.float32))
    # Relative error of e4m3 rounding (3 mantissa bits) for normal values.
    big = np.abs(stack) > 2.0**-6 * scale
    error = np.abs(grid.astype(np.float32) * scale - stack)[big] / np.abs(stack)[big]
    assert error.max() <= 2.0**-4 + 1e-6


def test_fp8_stack_reads_bf16_bits():
    values = torch.randn(2, 8, 16).to(torch.bfloat16)
    bits = values.view(torch.int16).numpy().view(np.uint16)
    grid, scale = quantize_fp8_stack(bits)
    expected, expected_scale = quantize_fp8_stack(values.float().numpy())
    assert scale == expected_scale
    np.testing.assert_array_equal(grid, expected)


def test_fp8_stack_rejects_zero_weights():
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_stack(np.zeros((2, 4, 4), np.float32))


def test_committed_scales_cover_the_manifest_model():
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["quantization"] == "fp8" and manifest["precision"] == "bf16"
    (case,) = manifest["testcases"]
    assert case["premerge"] and 0 < case["teacher_forced_kl_mean"] < 1
    assert 0 < case["teacher_forced_top1_min"] < 1
    table = json.loads(SCALES.read_text())
    keys = [key for key in table if key.startswith("mellum-h2304-l28-e64-i896-n")]
    assert len(keys) == 1
    scales = table[keys[0]]
    expected = {scale_name(layer) for layer in range(28)}
    assert set(scales) == expected
    assert all(np.isfinite(value) and value > 0 for value in scales.values())


def test_unknown_checkpoint_and_bad_tables_raise(checkpoint, tmp_path):  # noqa: F811
    cfg = _config(checkpoint)
    weights = model.load_weights(checkpoint, cfg, "bf16")
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        load_activation_scales(cfg, weights["model.norm.weight"])
    path = _tiny_scales(cfg, weights, tmp_path)
    table = json.loads(path.read_text())
    key = next(iter(table))
    del table[key][scale_name(2)]
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="no layer.2.experts.gate_up"):
        load_activation_scales(cfg, weights["model.norm.weight"], path)
    for bad in (None, 0.0, -1.0, float("nan"), True):
        table[key][scale_name(2)] = bad
        path.write_text(json.dumps(table))
        with pytest.raises(ValueError, match="finite and positive"):
            load_activation_scales(cfg, weights["model.norm.weight"], path)


def test_recipe_quantizes_only_the_routed_experts(checkpoint, tmp_path):  # noqa: F811
    cfg = _config(checkpoint)
    weights = model.load_weights(checkpoint, cfg, "bf16")
    before = set(weights)
    ctx = calibrate_mellum_fp8(cfg, weights, _tiny_scales(cfg, weights, tmp_path))
    assert sorted(ctx.experts) == list(range(cfg["num_hidden_layers"]))
    assert all(set(entry) == {"gate_up"} for entry in ctx.experts.values())
    # The quantized gate/up stacks leave the bf16 dict; the down stacks and the rest stay bf16.
    assert before - set(weights) == {
        f"model.layers.{layer}.mlp.experts.gate_up" for layer in range(cfg["num_hidden_layers"])
    }
    assert weights["model.layers.1.mlp.experts.down"].dtype == np.uint16
    assert ctx.experts[1]["gate_up"].input_scale == pytest.approx(8.0 / FP8_E4M3_MAX)
    assert ctx.experts[1]["gate_up"].grid.dtype == np.float16


def test_already_quantized_checkpoint_is_rejected(checkpoint, tmp_path):  # noqa: F811
    cfg = _config(checkpoint)
    weights = model.load_weights(checkpoint, cfg, "bf16")
    path = _tiny_scales(cfg, weights, tmp_path)
    weights["model.layers.2.self_attn.q_proj.weight_scale"] = np.ones(1, np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_mellum_fp8(cfg, weights, path)
    del weights["model.layers.2.self_attn.q_proj.weight_scale"]
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_mellum_fp8(dict(cfg, quantization_config={"quant_method": "fp8"}), weights, path)


def _request(quantization, precision="bf16"):
    return SimpleNamespace(
        dynamic_kv_cache=False,
        task="text_continuation",
        backend="trt",
        precision=precision,
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        quantization=quantization,
        fp32_layers=(),
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
    )


@pytest.mark.parametrize("quantization", ["nvfp4", "int4_awq", "fp8_kv"])
def test_build_rejects_other_quantizations(quantization):
    with pytest.raises(NotImplementedError, match="quantization none or fp8"):
        model.build(_request(quantization), writer=None)


def test_fp8_requires_bf16_precision():
    with pytest.raises(ValueError, match="requires precision bf16"):
        model.build(_request("fp8", "fp32"), writer=None)
    with pytest.raises(ValueError, match="requires precision bf16"):
        model.build_engine({}, {}, 16, io.BytesIO(), quant=object(), precision="fp32")


def test_calibration_tool_samples(tmp_path):
    assert [calibrate_fp8_scales.module_limit(i) for i in range(4)] == [1024, 512, 512, 512]

    class Tokenizer:
        def __call__(self, text):
            return SimpleNamespace(input_ids=list(range(len(text))))

    paths = []
    for index, size in enumerate([2000, 100, 1500, 3000, 1200]):
        path = tmp_path / f"m{index}.py"
        path.write_text("x" * size)
        paths.append(path)
    # Module 1 is too short, module 3 is left for evaluation.
    samples = calibrate_fp8_scales.code_samples(Tokenizer(), paths)
    assert [len(ids) for ids in samples] == [1024, 512, 512]


def _plan(weights, cfg, quant) -> bytes:
    stream = io.BytesIO()
    model.build_engine(weights, cfg, LENGTH, stream, quant=quant, precision="bf16")
    return stream.getvalue()


def test_tiny_fp8_engine_matches_the_bf16_engine(checkpoint, tmp_path):  # noqa: F811
    if not torch.cuda.is_available():
        pytest.fail("the FP8 engine test needs a CUDA GPU")
    cfg = _config(checkpoint)
    bf16_plan = _plan(model.load_weights(checkpoint, cfg, "bf16"), cfg, None)
    weights = model.load_weights(checkpoint, cfg, "bf16")
    tokens = np.random.default_rng(3).integers(0, cfg["vocab_size"], 12).tolist()
    reference = _decode(bf16_plan, cfg, tokens)
    ctx = calibrate_mellum_fp8(cfg, weights, _tiny_scales(cfg, weights, tmp_path))
    fp8_plan = _plan(weights, cfg, ctx)
    logits = _decode(fp8_plan, cfg, tokens)
    assert torch.isfinite(logits).all()
    cosine = torch.nn.functional.cosine_similarity(logits, reference, dim=-1)
    assert float(cosine.min()) > 0.98
    # The gate/up experts are stored as FP8: the plan is smaller than the bf16 one.
    assert len(fp8_plan) < 0.85 * len(bf16_plan)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(fp8_plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "fp8" in info.lower() or "e4m3" in info.lower()
