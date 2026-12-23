# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ERNIE 4.5 MoE FP8 expert quantization: weights, scales, recipe, build contract and a tiny engine."""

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
    load_activation_scales,
    outlier_scales,
    quantize_ernie4_5_moe_fp8,
    quantize_fp8_stack,
    scale_key,
    scale_name,
)
from .test_engine import LENGTH, _config, _decode, checkpoint  # noqa: E402, F401

SCALES = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
MANIFEST = Path(__file__).parent / "manifests" / "ernie4.5-21b-thinking-fp8.json"


def _tiny_scales(cfg: dict, weights: dict, tmp_path: Path, down_null=()) -> Path:
    scales = {}
    for layer in cfg["_sparse_layers"]:
        # Above the largest expert inputs of the random tiny model, so nothing is clipped.
        scales[scale_name(layer, "gate_up")] = 16.0 / FP8_E4M3_MAX
        scales[scale_name(layer, "down")] = None if layer in down_null else 64.0 / FP8_E4M3_MAX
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
    rng = np.random.default_rng(2)
    values = torch.from_numpy(rng.standard_normal((2, 16, 32)).astype(np.float32))
    bits = values.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    grid, scale = quantize_fp8_stack(bits)
    expected_grid, expected_scale = quantize_fp8_stack(values.to(torch.bfloat16).float().numpy())
    assert scale == expected_scale
    np.testing.assert_array_equal(grid, expected_grid)


def test_fp8_stack_rejects_zero_weights():
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_stack(np.zeros((2, 4, 4), np.float32))


def test_outlier_rule_only_drops_large_down_inputs():
    scales = {scale_name(layer, "down"): 1.0 for layer in range(1, 12)}
    scales[scale_name(5, "down")] = 21.0
    scales[scale_name(6, "down")] = 19.0
    scales.update({scale_name(layer, "gate_up"): 100.0 for layer in range(1, 12)})
    result = outlier_scales(scales)
    assert [name for name, value in result.items() if value is None] == [scale_name(5, "down")]


def test_committed_scales_cover_the_manifest_model():
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["quantization"] == "fp8" and manifest["precision"] == "bf16"
    (case,) = manifest["testcases"]
    assert case["premerge"] and 0 < case["teacher_forced_kl_mean"] < 1
    assert 0 < case["teacher_forced_top1_min"] < 1
    table = json.loads(SCALES.read_text())
    keys = [key for key in table if key.startswith("ernie4_5_moe-h2560-l28-e64-i1536-n")]
    assert len(keys) == 1
    scales = table[keys[0]]
    layers = range(1, 28)
    expected = {scale_name(layer, p) for layer in layers for p in ("gate_up", "down")}
    assert set(scales) == expected
    assert all(scales[scale_name(layer, "gate_up")] > 0 for layer in layers)
    unquantized = sorted(int(name.split(".")[1]) for name, value in scales.items() if value is None)
    assert unquantized == [27]
    assert outlier_scales({k: v for k, v in scales.items() if v is not None}) == {
        k: v for k, v in scales.items() if v is not None
    }


def test_unknown_checkpoint_and_incomplete_table_raise(checkpoint, tmp_path):  # noqa: F811
    cfg = _config(checkpoint)
    weights = model.load_weights(checkpoint, cfg, "bf16")
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        load_activation_scales(cfg, weights["model.norm.weight"])
    path = _tiny_scales(cfg, weights, tmp_path)
    table = json.loads(path.read_text())
    key = next(iter(table))
    del table[key][scale_name(2, "down")]
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="no layer.2.experts.down"):
        load_activation_scales(cfg, weights["model.norm.weight"], path)
    table[key][scale_name(2, "down")] = 0.1
    table[key][scale_name(2, "gate_up")] = None
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="no scale for layer.2.experts.gate_up"):
        load_activation_scales(cfg, weights["model.norm.weight"], path)


def test_recipe_quantizes_only_the_routed_experts(checkpoint, tmp_path):  # noqa: F811
    cfg = _config(checkpoint)
    weights = model.load_weights(checkpoint, cfg, "bf16")
    before = set(weights)
    ctx = quantize_ernie4_5_moe_fp8(
        cfg, weights, _tiny_scales(cfg, weights, tmp_path, down_null=(2,))
    )
    assert sorted(ctx.experts) == [1, 2]
    assert ctx.experts[2]["down"] is None and ctx.experts[2]["gate_up"] is not None
    # Quantized stacks leave the weight dict; the bf16 down of layer 2 and everything else stay.
    assert before - set(weights) == {
        "model.layers.1.mlp.experts.gate_up",
        "model.layers.1.mlp.experts.down",
        "model.layers.2.mlp.experts.gate_up",
    }
    assert ctx.experts[1]["gate_up"].input_scale == pytest.approx(16.0 / FP8_E4M3_MAX)
    assert ctx.experts[1]["down"].grid.dtype == np.float16


def test_already_quantized_checkpoint_is_rejected(checkpoint, tmp_path):  # noqa: F811
    cfg = _config(checkpoint)
    weights = model.load_weights(checkpoint, cfg, "bf16")
    weights["model.layers.1.self_attn.q_proj.weight_scale"] = np.ones(1, np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        quantize_ernie4_5_moe_fp8(cfg, weights, _tiny_scales(cfg, weights, tmp_path))


@pytest.mark.parametrize("quantization", ["nvfp4", "int4_awq", "fp8_kv"])
def test_build_rejects_other_quantizations(quantization):
    request = SimpleNamespace(
        dynamic_kv_cache=False,
        task="text_continuation",
        backend="trt",
        precision="bf16",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        quantization=quantization,
        fp32_layers=(),
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
        max_prefill_tokens=None,
    )
    with pytest.raises(NotImplementedError, match="quantization none or fp8"):
        model.build(request, writer=None)


def test_calibration_tool_samples():
    assert [calibrate_fp8_scales.token_limit(i) for i in range(8)] == [512] * 7 + [1024]

    class Tokenizer:
        def apply_chat_template(self, messages, tokenize):
            assert not tokenize
            return "|".join(f"{m['role']}:{m['content']}" for m in messages)

    text = calibrate_fp8_scales.chat_text(Tokenizer(), "body", "short")
    assert text == "user:Summarize the following news article.\n\nbody|assistant:short"


@pytest.mark.parametrize("precision", ["bf16", "fp32"])
def test_tiny_fp8_engine_matches_the_unquantized_engine(checkpoint, tmp_path, precision):  # noqa: F811
    if not torch.cuda.is_available():
        pytest.fail("the FP8 engine test needs a CUDA GPU")
    cfg = _config(checkpoint)
    tokens = np.random.default_rng(3).integers(0, cfg["vocab_size"], 12).tolist()
    stream = io.BytesIO()
    model.build_engine(
        model.load_weights(checkpoint, cfg, precision), cfg, LENGTH, stream, precision=precision
    )
    reference_plan = stream.getvalue()
    reference = _decode(reference_plan, cfg, tokens)
    weights = model.load_weights(checkpoint, cfg, precision)
    ctx = quantize_ernie4_5_moe_fp8(
        cfg, weights, _tiny_scales(cfg, weights, tmp_path, down_null=(2,))
    )
    stream = io.BytesIO()
    model.build_engine(weights, cfg, LENGTH, stream, quant=ctx, precision=precision)
    fp8_plan = stream.getvalue()
    logits = _decode(fp8_plan, cfg, tokens)
    assert torch.isfinite(logits).all()
    cosine = torch.nn.functional.cosine_similarity(logits, reference, dim=-1)
    assert float(cosine.min()) > 0.98
    # The experts are stored as FP8: the plan is smaller than the unquantized one.
    assert len(fp8_plan) < 0.9 * len(reference_plan)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(fp8_plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "fp8" in info.lower() or "e4m3" in info.lower()
