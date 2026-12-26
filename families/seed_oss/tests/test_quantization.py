# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Seed-OSS FP8 quantization: weight scaling, projection coverage, calibration tool, engines."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
trt = pytest.importorskip("tensorrt")

from families.seed_oss import calibrate_fp8_scales  # noqa: E402
from families.seed_oss import quantization as quantization_module  # noqa: E402
from families.seed_oss.config import Config, read_config, tensor_shapes  # noqa: E402
from families.seed_oss.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    LAYER_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)
from families.seed_oss.tests.test_config import CONFIG  # noqa: E402

TINY = Config(64, 128, 4, 2, 16, 2, 256, 64, 1, 1e-5, 10000.0)


def _tiny_weights(seed=0):
    """Random BF16 weights (raw uint16 bits) for every tensor of the tiny config."""
    generator = torch.Generator().manual_seed(seed)
    weights = {}
    for name, shape in tensor_shapes(TINY).items():
        if name.endswith("norm.weight"):
            values = torch.ones(shape)
        else:
            values = torch.randn(shape, generator=generator) * 0.05
        weights[name] = values.to(torch.bfloat16).view(torch.uint16).numpy()
    return weights


def _all_scales(value=0.02):
    return {name: value for name in projections(TINY)}


@pytest.fixture
def tiny(monkeypatch):
    scales = _all_scales()
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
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
    assert len(ctx.entries) == TINY.layers * len(LAYER_PROJECTIONS)
    for name in ("lm_head", "model.embed_tokens", "model.norm"):
        assert not ctx.should_quantize(name) and ctx.matmul(name) is None
    entry = ctx.entries["model.layers.1.mlp.down_proj"]
    assert entry.packed.shape == (TINY.width, TINY.intermediate)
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
    with pytest.raises(NotImplementedError, match="nvfp4"):
        make_quant_context(weights, TINY, "nvfp4")
    quantized = dict(weights, **{"model.layers.0.mlp.up_proj.weight_scale": np.ones(1)})
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(quantized, TINY, "fp8")
    widened = dict(weights)
    widened["model.layers.0.mlp.up_proj.weight"] = np.zeros((128, 64), np.float32)
    with pytest.raises(ValueError, match="uint16"):
        make_quant_context(widened, TINY, "fp8")


def test_unknown_model_config_is_reported():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        make_quant_context(_tiny_weights(), TINY, "fp8")


def test_committed_scales_cover_the_checkpoint():
    """The committed table covers every projection of Hermes-4.3-36B with positive scales."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    config = read_config(CONFIG, 4096)
    assert sorted(table) == [scale_key(config)] == ["seed_oss-h5120-l64-i27648"]
    scales = table[scale_key(config)]
    assert sorted(scales) == sorted(projections(config))
    assert all(v is None or (np.isfinite(v) and v > 0) for v in scales.values())
    # The only outlier is the down projection of layer 60.
    assert [name for name, value in scales.items() if value is None] == [
        "model.layers.60.mlp.down_proj"
    ]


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
    scales = {n: 0.1 for n in projections(Config(64, 128, 4, 2, 16, 5, 256, 64, 1, 1e-5, 1e4))}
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
    settings = trt.Builder(trt.Logger(trt.Logger.ERROR)).create_builder_config()
    make_quant_context(weights, TINY, "fp8").configure(settings)
    assert settings.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


def _prefill_logits(plan, tokens):
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    stream = torch.cuda.current_stream()
    context.set_optimization_profile_async(0, stream.cuda_stream)
    rows = len(tokens)
    active = 32
    inputs = {
        "token_id": torch.tensor(tokens, dtype=torch.int32, device="cuda"),
        "position_id": torch.arange(rows, dtype=torch.int32, device="cuda"),
        "cache_write_indices": torch.zeros(1, dtype=torch.int32, device="cuda"),
        "key_value_lengths": torch.tensor([rows], dtype=torch.int32, device="cuda"),
        "key_positions": torch.arange(active, dtype=torch.int32, device="cuda"),
    }
    tensors = dict(inputs)
    shape = (1, TINY.kv_heads, TINY.capacity, TINY.head_dim)
    for layer in range(TINY.layers):
        for kind in ("k", "v"):
            cache = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
            tensors[f"cache_{kind}_{layer}"] = tensors[f"present_{kind}_{layer}"] = cache
    tensors["logits"] = torch.empty((1, TINY.vocab), dtype=torch.float32, device="cuda")
    for name, tensor in inputs.items():
        context.set_input_shape(name, tuple(tensor.shape))
    for name, tensor in tensors.items():
        context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return engine, tensors["logits"].reshape(-1).cpu()


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_engine_builds_and_tracks_bf16(tiny):
    """The tiny FP8 engine has FP8 layers, finite logits and tracks the BF16 engine."""
    from families.seed_oss.graph import build_engine

    weights, _ = tiny
    tokens = [3, 17, 99, 5, 200, 42, 7, 8]
    _, plain = _prefill_logits(build_engine(TINY, weights, False), tokens)
    plan = build_engine(TINY, weights, False, quant_ctx=make_quant_context(weights, TINY, "fp8"))
    engine, quant = _prefill_logits(plan, tokens)
    assert torch.isfinite(quant).all()
    assert torch.nn.functional.cosine_similarity(plain, quant, dim=0).item() > 0.98
    inspector = engine.create_engine_inspector()
    assert "FP8" in inspector.get_engine_information(trt.LayerInformationFormat.JSON)
