# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HyperCLOVAX FP8 quantization: weight scaling, projection coverage, calibration tool, engines."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
trt = pytest.importorskip("tensorrt")

from tensorrt_model_connect import BuildRequest  # noqa: E402
from families.hyperclovax import calibrate_fp8_scales  # noqa: E402
from families.hyperclovax import quantization as quantization_module  # noqa: E402
from families.hyperclovax.model import (  # noqa: E402
    BF16,
    PROJECTIONS,
    bf16_weights,
    build,
    compile_engine,
    required_shapes,
)
from families.hyperclovax.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    WEIGHT_SCALE_FLOOR,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)

TINY = {
    "model_type": "hyperclovax",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 96,
    "max_position_embeddings": 16,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "hidden_act": "silu",
    "use_post_norm": True,
    "embedding_multiplier": 3.0,
    "attention_multiplier": 0.25,
    "residual_multiplier": 0.7,
    "logits_scaling": 0.25,
}
# HyperCLOVAX-SEED-Think-14B.
CHECKPOINT = {"hidden_size": 6144, "num_hidden_layers": 38, "intermediate_size": 14336}
# Projections of the checkpoint stored as null (kept BF16).
OUTLIERS = []


def _tiny_weights(seed=0):
    """Random weights of the tiny config: BF16 where a bf16 build keeps BF16, else FP32."""
    generator = torch.Generator().manual_seed(seed)
    rounded = bf16_weights(TINY)
    weights = {}
    for name, shape in required_shapes(TINY).items():
        values = (
            torch.ones(shape)
            if name.endswith("norm.weight") or "post_norm" in name
            else torch.randn(shape, generator=generator) * 0.1
        )
        weights[name] = values.numpy().astype(BF16 if name in rounded else np.float32)
    return weights


@pytest.fixture
def tiny(monkeypatch):
    scales = {name: 0.02 for name in projections(TINY)}
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _config: scales)
    return _tiny_weights(), scales


def test_fp8_weight_scale_is_amax_over_448():
    weight = torch.randn(16, 32, generator=torch.Generator().manual_seed(1)) * 0.1
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(weight.abs().max()) / 448.0)
    restored = torch.from_numpy(packed).view(torch.float8_e4m3fn).float() * scale
    assert float((restored - weight).abs().max()) <= 0.07 * float(weight.abs().max())


def test_fp8_weight_scale_has_a_floor():
    for weight in (torch.zeros(4, 4), torch.full((4, 4), 1e-30)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR
        assert torch.isfinite(torch.from_numpy(packed).view(torch.float8_e4m3fn).float()).all()
    with pytest.raises(ValueError, match="non-finite"):
        quantize_fp8_weight(torch.full((2, 2), float("nan")))


def test_every_decoder_projection_is_quantized_and_the_rest_is_not(tiny):
    weights, _ = tiny
    ctx = make_quant_context(weights, TINY, "fp8")
    assert len(ctx.entries) == TINY["num_hidden_layers"] * len(PROJECTIONS)
    for name in ("lm_head", "model.embed_tokens", "model.norm"):
        assert ctx.matmul(name) is None
    entry = ctx.entries["model.layers.1.mlp.down_proj"]
    assert entry.packed.shape == (TINY["hidden_size"], TINY["intermediate_size"])
    assert entry.packed.dtype == np.uint8


def test_null_missing_and_stale_scales(tiny):
    weights, scales = tiny
    scales["model.layers.0.mlp.down_proj"] = None
    assert make_quant_context(weights, TINY, "fp8").matmul("model.layers.0.mlp.down_proj") is None
    del scales["model.layers.0.mlp.down_proj"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales"):
        make_quant_context(weights, TINY, "fp8")
    scales["model.layers.0.mlp.down_proj"] = 0.1
    scales["model.layers.7.mlp.up_proj"] = 0.1
    with pytest.raises(ValueError, match="without a projection"):
        make_quant_context(weights, TINY, "fp8")


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), True, "0.1"])
def test_invalid_scales_are_refused(tiny, bad):
    weights, scales = tiny
    scales["model.layers.1.self_attn.k_proj"] = bad
    with pytest.raises(ValueError, match="finite and positive"):
        make_quant_context(weights, TINY, "fp8")


def test_other_formats_and_quantized_checkpoints_are_refused(tiny):
    weights, _ = tiny
    with pytest.raises(NotImplementedError, match="int4"):
        make_quant_context(weights, TINY, "int4")
    quantized = dict(weights, **{"model.layers.0.mlp.up_proj.weight_scale": np.ones(1)})
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(quantized, TINY, "fp8")
    widened = dict(weights)
    widened["model.layers.0.mlp.up_proj.weight"] = np.zeros((128, 64), np.float32)
    with pytest.raises(ValueError, match="must be BF16"):
        make_quant_context(widened, TINY, "fp8")


def test_unknown_model_config_is_reported():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        make_quant_context(_tiny_weights(), TINY, "fp8")


def test_fp8_requires_bf16_before_weights(tmp_path):
    request = BuildRequest(
        tmp_path,
        tmp_path / "out.bundle",
        "hyperclovax",
        "text_generation",
        "fp32",
        quantization="fp8",
    )
    with pytest.raises(ValueError, match="precision=bf16"):
        build(request, None)
    with pytest.raises(NotImplementedError, match="none or fp8"):
        build(replace(request, precision="bf16", quantization="nvfp4"), None)


def test_committed_scales_cover_the_checkpoint():
    """The committed table covers every projection of the 14B checkpoint with positive scales."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert sorted(table) == [scale_key(CHECKPOINT)] == ["hyperclovax-h6144-l38-i14336"]
    scales = table[scale_key(CHECKPOINT)]
    assert sorted(scales) == sorted(projections(CHECKPOINT))
    assert all(v is None or (np.isfinite(v) and v > 0) for v in scales.values())
    assert [name for name, value in scales.items() if value is None] == OUTLIERS


def test_calibration_tool_names_outliers_and_cli(monkeypatch, tmp_path):
    name = calibrate_fp8_scales.projection_name
    assert name("model.layers.3.mlp.up_proj") == "model.layers.3.mlp.up_proj"
    assert name("model.layers.0.self_attn.o_proj") == "model.layers.0.self_attn.o_proj"
    assert name("lm_head") is None
    assert name("model.layers.3.mlp.up_proj.input_quantizer") is None

    class _Template:
        def apply_chat_template(self, messages, tokenize):
            assert tokenize is False
            return "|".join(message["content"] for message in messages)

    rendered = calibrate_fp8_scales.render_prompt(_Template(), [{"content": "a"}, {"content": "b"}])
    assert rendered == "a|b"
    scales = {n: 0.1 for n in projections({**TINY, "num_hidden_layers": 5})}
    scales["model.layers.2.mlp.down_proj"] = 5.0
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert [n for n, v in marked.items() if v is None] == ["model.layers.2.mlp.down_proj"]
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch_prompts", lambda *args: calls.append(args))
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr("sys.argv", ["c", "fetch", "--out", str(tmp_path)])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv", ["c", "calibrate", "--model-dir", str(tmp_path), "--prompts", str(tmp_path)]
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path, 48), (tmp_path, tmp_path, 1024)]


def test_build_options_keep_layer_names(tiny):
    weights, _ = tiny
    options = trt.Builder(trt.Logger(trt.Logger.ERROR)).create_builder_config()
    make_quant_context(weights, TINY, "fp8").configure(options)
    assert options.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


def _decode_logits(plan, tokens, capacity=8):
    """Run the tiny decoder one token at a time, like the native runtime; last logits."""
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    width = TINY["num_key_value_heads"] * TINY["head_dim"]
    cache = {
        f"past_{kind}_{layer}": torch.zeros(capacity, width, device="cuda")
        for layer in range(TINY["num_hidden_layers"])
        for kind in ("k", "v")
    }
    for position, token in enumerate(tokens):
        inputs = {
            **cache,
            "input_ids": torch.tensor([token], dtype=torch.int32, device="cuda"),
            "position": torch.tensor([position], dtype=torch.int32, device="cuda"),
        }
        outputs = {
            name.replace("past_", "present_"): torch.empty_like(value)
            for name, value in cache.items()
        }
        outputs["logits"] = torch.empty(1, TINY["vocab_size"], device="cuda")
        for name, tensor in {**inputs, **outputs}.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        cache = {
            name.replace("present_", "past_"): value
            for name, value in outputs.items()
            if name != "logits"
        }
    return engine, outputs["logits"].reshape(-1).cpu()


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_engine_builds_and_tracks_bf16(tiny):
    """The tiny FP8 engine has FP8 layers, finite logits and tracks the bf16 engine."""
    weights, _ = tiny
    tokens = [3, 17, 90, 5, 60, 42, 7]
    _, plain = _decode_logits(compile_engine(TINY, weights, 8), tokens)
    ctx = make_quant_context(weights, TINY, "fp8")
    engine, quant = _decode_logits(compile_engine(TINY, weights, 8, quant_ctx=ctx), tokens)
    assert torch.isfinite(quant).all()
    assert torch.nn.functional.cosine_similarity(plain, quant, dim=0).item() > 0.98
    inspector = engine.create_engine_inspector()
    assert "FP8" in inspector.get_engine_information(trt.LayerInformationFormat.JSON)
