# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idefics2 FP8 and NVFP4 self-quantization: weights, scale file, recipe and tiny engines."""

import json
from pathlib import Path
import sys

import ml_dtypes
import numpy as np
import pytest
import tensorrt as trt

from tensorrt_model_connect import BuildRequest
from families.idefics2 import calibrate_scales, quantization as q
from families.idefics2.model import build

CONFIG = {"text_config": {"hidden_size": 4096, "num_hidden_layers": 32, "intermediate_size": 14336}}
TABLE = json.loads((Path(q.__file__).parent / q.ACTIVATION_SCALES_FILENAME).read_text())
KEY = "idefics2-h4096-l32-i14336"


def _norm():
    norm = np.zeros(4096, dtype=np.float32)
    norm[:8] = TABLE[KEY]["final_norm_head"]
    return norm


def test_fp8_weight_scale_and_round_trip():
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((64, 48)).astype(np.float32)
    packed, scale = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() * 2**-4
    _, floor = q.quantize_fp8_weight(np.zeros((4, 4), np.float32))
    assert floor == q.WEIGHT_SCALE_FLOOR
    with pytest.raises(ValueError, match="nonfinite"):
        q.quantize_fp8_weight(np.full((2, 2), np.nan, np.float32))


def test_nvfp4_weight_format():
    rng = np.random.default_rng(1)
    weight = rng.standard_normal((8, 64)).astype(np.float32)
    weight[0, :16] = 0
    packed, block_scale, scale_2 = q.quantize_nvfp4_weight(weight)
    assert packed.shape == (8, 32) and block_scale.shape == (8, 4)
    assert packed.dtype == block_scale.dtype == np.uint8
    assert scale_2 == np.float32(np.abs(weight).max() * np.float32(1 / 2688))
    codes = np.stack([packed & 15, packed >> 4], -1).reshape(8, 64)
    grid = np.asarray([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    values = grid[codes & 7] * np.where(codes >= 8, -1, 1)
    scales = block_scale.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    assert scales[0, 0] == 1 and not values[0, :16].any()
    restored = values * np.repeat(scales, 16, 1) * scale_2
    block_step = np.repeat(scales, 16, 1) * scale_2  # half the largest grid gap is 1 x scale
    assert (np.abs(restored - weight) <= block_step + 1e-6).all()
    with pytest.raises(ValueError, match="blocks of 16"):
        q.quantize_nvfp4_weight(np.ones((2, 24), np.float32))


def test_committed_scale_file():
    assert sorted(TABLE) == [KEY] and q.scale_key(CONFIG) == KEY
    scales = TABLE[KEY]["scales"]
    expected = {f"layer.{i}.{stem}" for i in range(32) for _, stem in q.PROJECTIONS}
    assert set(scales) == expected
    assert [k for k, v in scales.items() if v is None] == ["layer.1.w_down"]
    assert all(v > 0 for v in scales.values() if v is not None)
    head = np.asarray(TABLE[KEY]["final_norm_head"], np.float32)
    assert head.tolist() == TABLE[KEY]["final_norm_head"]


def test_projection_names():
    assert q.projection_name("model.text_model.layers.7.mlp.down_proj") == "layer.7.w_down"
    assert q.projection_name("model.text_model.layers.0.self_attn.o_proj") == "layer.0.w_o"
    for other in (
        "model.vision_model.encoder.layers.0.self_attn.q_proj",
        "model.connector.perceiver_resampler.layers.0.self_attn.q_proj",
        "model.connector.modality_projection.down_proj",
        "model.text_model.layers.7.mlp.down_proj.input_quantizer",
        "lm_head",
    ):
        assert q.projection_name(other) is None


def test_outlier_rule():
    scales = {f"layer.{i}.{stem}": 1.0 for i in range(4) for _, stem in q.PROJECTIONS}
    scales["layer.2.w_down"] = 25.0
    kept = calibrate_scales.drop_outliers(scales)
    assert kept["layer.2.w_down"] is None and kept["layer.3.w_down"] == 1.0


def test_recipe():
    fp8 = q.decoder_quantization(CONFIG, _norm(), "fp8")
    assert len(fp8.input_scales) == 223 and not fp8.nvfp4
    assert not fp8.quantized("model.text_model.layers.1.mlp.down_proj")
    assert fp8.quantized("model.text_model.layers.1.mlp.up_proj")
    nvfp4 = q.decoder_quantization(CONFIG, _norm(), "nvfp4")
    assert nvfp4.nvfp4 == {
        name for name in nvfp4.input_scales if name.rsplit(".", 1)[1] in q.NVFP4_PROJECTIONS
    }
    with pytest.raises(ValueError, match="none, fp8 or nvfp4"):
        q.decoder_quantization(CONFIG, _norm(), "int8")
    other = _norm()
    other[0] += 1
    with pytest.raises(NotImplementedError, match="calibrate_scales.py"):
        q.decoder_quantization(CONFIG, other, "fp8")
    with pytest.raises(NotImplementedError, match="no calibrated"):
        q.decoder_quantization(
            {"text_config": {**CONFIG["text_config"], "num_hidden_layers": 2}}, _norm(), "fp8"
        )


@pytest.mark.parametrize("bad", [0.0, float("nan"), True, "0.1"])
def test_invalid_scale(bad):
    scales = {f"layer.{i}.{stem}": 0.1 for i in range(32) for _, stem in q.PROJECTIONS}
    scales["layer.3.w_q"] = bad
    with pytest.raises(ValueError, match="finite and positive"):
        q.decoder_quantization(CONFIG, None, "fp8", scales=scales)
    del scales["layer.3.w_q"]
    with pytest.raises(ValueError, match="no entry"):
        q.decoder_quantization(CONFIG, None, "fp8", scales=scales)


def test_dual_gemm_route():
    class Options:
        all_build_routes = "peep:match_dual_gemm"
        build_route = ""
        profiling_verbosity = None

    fp8 = Options()
    q.QuantContext({"layer.0.w_gate": 0.1, "layer.0.w_up": 0.1}).configure(fp8)
    assert fp8.build_route == "-peep:match_dual_gemm=off"
    assert fp8.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
    fp4 = Options()
    names = {"layer.0.w_gate", "layer.0.w_up"}
    q.QuantContext(dict.fromkeys(names, 0.1), frozenset(names)).configure(fp4)
    assert fp4.build_route == ""


def test_build_refuses_unsupported_quantization(tmp_path):
    for precision, quantization, message in (
        ("fp32", "fp8", "fp16 or bf16"),
        ("fp16", "int8", "none, fp8 or nvfp4"),
    ):
        request = BuildRequest(
            model_dir=tmp_path,
            output_path=tmp_path / "model.bundle",
            family="idefics2",
            task="images_text_to_text",
            precision=precision,
            quantization=quantization,
        )
        with pytest.raises(ValueError, match=message):
            build(request, None)


def test_calibration_cli(monkeypatch, tmp_path, capsys):
    samples = tmp_path / "samples.jsonl"
    samples.write_text(json.dumps({"image": "x.png", "prompt": "p", "suffix": "s"}) + "\n")
    seen = {}

    def fake(model_dir, rows, out):
        seen.update(model_dir=model_dir, rows=rows, out=out)
        return {"scales": {"layer.0.w_q": 0.1, "layer.1.w_down": None}}, {}

    monkeypatch.setattr(calibrate_scales, "calibrate", fake)
    monkeypatch.setattr(
        sys, "argv", ["x", "--model-dir", str(tmp_path), "--samples", str(samples), "--out", "o"]
    )
    calibrate_scales.main()
    assert seen["rows"] == [{"image": "x.png", "prompt": "p", "suffix": "s"}]
    assert "2 scales (1 outliers)" in capsys.readouterr().out


def _tiny():
    import torch
    from transformers import Idefics2Config, Idefics2ForConditionalGeneration

    torch.manual_seed(5)
    config = Idefics2Config(
        image_token_id=61,
        vision_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_hidden_layers=1,
            image_size=56,
            patch_size=14,
        ),
        text_config=dict(
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
            vocab_size=96,
            max_position_embeddings=128,
            sliding_window=128,
        ),
        perceiver_config=dict(
            resampler_n_latents=4,
            resampler_depth=1,
            resampler_n_heads=4,
            num_key_value_heads=2,
            resampler_head_dim=8,
        ),
    )
    model = Idefics2ForConditionalGeneration(config).eval()
    weights = {k: v.detach().float().numpy().copy() for k, v in model.state_dict().items()}
    return config.to_dict(), weights


def _text_logits(plan):
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    ids = torch.zeros(1, 48, dtype=torch.int32)
    ids[0, :40] = torch.arange(40) % 50 + 3
    ids[0, 2:22] = 61
    indices = torch.zeros(1, 48, dtype=torch.int32)
    indices[0, 2:22] = torch.arange(20, dtype=torch.int32)
    tensors = {
        "input_ids": ids,
        "image_indices": indices,
        "image_features": torch.randn(20, 64, generator=torch.Generator().manual_seed(3)),
        "last_index": torch.tensor([39], dtype=torch.int32),
        "logits": torch.zeros(1, 1, 96),
    }
    tensors = {k: v.cuda() for k, v in tensors.items()}
    for name, value in tensors.items():
        context.set_tensor_address(name, value.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return tensors["logits"].reshape(-1).cpu().double()


@pytest.mark.parametrize("mode", ["fp8", "nvfp4"])
def test_tiny_quantized_text_engine(mode):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    if mode == "nvfp4" and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("NVFP4 needs a Blackwell GPU")
    from families.idefics2.model import compile_engine

    config, weights = _tiny()
    reference = _text_logits(compile_engine(weights, config, 48, 28, "text", dtype=trt.float16))
    scales = {f"layer.{i}.{stem}": 0.02 for i in range(2) for _, stem in q.PROJECTIONS}
    quant = q.decoder_quantization(config, None, mode, scales=scales)
    plan = compile_engine(weights, config, 48, 28, "text", dtype=trt.float16, quant=quant)
    assert len(quant.input_scales) == 14 and len(quant.nvfp4) == (14 if mode == "nvfp4" else 0)
    logits = _text_logits(plan)
    assert torch.isfinite(logits).all()
    cosine = float(torch.nn.functional.cosine_similarity(logits, reference, 0))
    assert cosine > (0.98 if mode == "fp8" else 0.9), cosine
