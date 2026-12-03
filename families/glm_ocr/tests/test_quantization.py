# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the GLM-OCR decoder: recipe, scale file, graph and build checks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import calibrate_fp8_scales, quantization  # noqa: E402
from ..graph import Net  # noqa: E402
from ..quantization import (  # noqa: E402
    PROJECTIONS,
    DecoderFP8,
    configure_build,
    decoder_fp8_context,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

LAYERS = 2
TEXT = SimpleNamespace(
    hidden_size=64,
    num_hidden_layers=LAYERS,
    intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=100,
)
CONFIG = SimpleNamespace(text=TEXT)


class _Checkpoint:
    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.tensors = {
            f"{quantization.PREFIX}.0.self_attn.q_proj.weight": rng.normal(size=(64, 64)),
            f"{quantization.PREFIX}.0.mlp.down_proj.weight": rng.normal(size=(64, 128)),
        }

    def get(self, name):
        return np.asarray(self.tensors[name], dtype=np.float32)


def _model_dir(tmp_path: Path, raw: dict | None = None) -> Path:
    (tmp_path / "config.json").write_text(json.dumps(raw or {"model_type": "glm_ocr"}))
    return tmp_path


def _table(value: float = 0.02, null: tuple[str, ...] = ()) -> dict:
    return {name: (None if name in null else value) for name in projection_names(LAYERS)}


def _use(monkeypatch, table) -> None:
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: table)


def test_projections_are_the_decoder_qkv_and_mlp() -> None:
    """q, k, v, gate/up and down of every decoder layer; o_proj and lm_head are not listed."""
    assert PROJECTIONS == (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "mlp.gate_up_proj",
        "mlp.down_proj",
    )
    assert len(projection_names(LAYERS)) == 5 * LAYERS


def test_weight_scale_is_amax_over_448() -> None:
    """Per-tensor scale amax / 448; the bytes decode back to the weight."""
    weight = np.random.default_rng(1).normal(size=(32, 16)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= float(np.abs(weight).max()) * 0.07
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((4, 4), np.float32))


def test_scale_key_names_the_config_and_weights() -> None:
    """The key holds the text config and two weight sums."""
    key = scale_key(CONFIG, _Checkpoint())
    assert key.startswith("glm-ocr-text-h64-l2-i128-n4-kv2-v100-w")
    assert scale_key(CONFIG, _Checkpoint(seed=1)) != key


def test_context_pairs_every_projection(monkeypatch, tmp_path) -> None:
    """Every projection gets its scale; a null entry stays BF16."""
    _use(monkeypatch, _table(null=(f"{quantization.PREFIX}.1.mlp.down_proj",)))
    ctx = decoder_fp8_context(CONFIG, _Checkpoint(), "fp8", "bf16", _model_dir(tmp_path))
    assert len(ctx.scales) == 5 * LAYERS - 1
    assert f"{quantization.PREFIX}.1.mlp.down_proj" not in ctx.scales
    assert ctx.scales[f"{quantization.PREFIX}.0.mlp.gate_up_proj"] == pytest.approx(0.02)


def test_missing_and_unknown_projections_are_errors(monkeypatch, tmp_path) -> None:
    """A projection missing from the file, or a scale for another module, fails the build."""
    table = _table()
    del table[f"{quantization.PREFIX}.0.self_attn.k_proj"]
    _use(monkeypatch, table)
    with pytest.raises(ValueError, match=r"layers\.0\.self_attn\.k_proj.*calibrate_fp8_scales"):
        decoder_fp8_context(CONFIG, _Checkpoint(), "fp8", "bf16", _model_dir(tmp_path))
    _use(monkeypatch, dict(_table(), **{f"{quantization.PREFIX}.0.self_attn.o_proj": 0.02}))
    with pytest.raises(ValueError, match=r"o_proj"):
        decoder_fp8_context(CONFIG, _Checkpoint(), "fp8", "bf16", _model_dir(tmp_path))


def test_refusals(monkeypatch, tmp_path) -> None:
    """nvfp4, fp32 and an already-quantized checkpoint are refused with a clear error."""
    _use(monkeypatch, _table())
    with pytest.raises(NotImplementedError, match="fp8"):
        decoder_fp8_context(CONFIG, _Checkpoint(), "nvfp4", "bf16", _model_dir(tmp_path))
    with pytest.raises(ValueError, match="bf16"):
        decoder_fp8_context(CONFIG, _Checkpoint(), "fp8", "fp32", _model_dir(tmp_path))
    quantized = _model_dir(tmp_path, {"quantization_config": {"quant_method": "fp8"}})
    with pytest.raises(ValueError, match="already quantized"):
        decoder_fp8_context(CONFIG, _Checkpoint(), "fp8", "bf16", quantized)


def test_unknown_checkpoint_names_the_tool(tmp_path) -> None:
    """A checkpoint without committed scales names the calibration tool."""
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        decoder_fp8_context(CONFIG, _Checkpoint(), "fp8", "bf16", _model_dir(tmp_path))


def test_committed_scales_cover_every_projection() -> None:
    """The committed table has a positive scale or null for every projection of its layers."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        layers = int(key.split("-l")[1].split("-")[0])
        assert set(scales) == set(projection_names(layers)), key
        assert all(v is None or (np.isfinite(v) and v > 0) for v in scales.values()), key
        assert any(v is not None for v in scales.values()), key


def test_calibration_scale_table_and_outlier_rule() -> None:
    """Scales are amax / 448 of the quantized projections; 20x the median of a kind is null."""
    amax = {name: 4.48 for name in projection_names(4)}
    amax[f"{quantization.PREFIX}.2.mlp.down_proj"] = 448.0
    amax["model.visual.blocks.0.mlp.down_proj"] = 1.0
    table, excluded = calibrate_fp8_scales.scale_table(amax, 4)
    assert set(table) == set(projection_names(4))
    assert table[f"{quantization.PREFIX}.0.self_attn.q_proj"] == pytest.approx(0.01)
    assert excluded == [f"{quantization.PREFIX}.2.mlp.down_proj"]
    del amax[f"{quantization.PREFIX}.3.mlp.gate_up_proj"]
    with pytest.raises(RuntimeError, match="gate_up_proj"):
        calibrate_fp8_scales.scale_table(amax, 4)


class _FakeBuilderConfig:
    def __init__(self, routes: str):
        self.all_build_routes = routes
        self.build_route = ""


@pytest.mark.parametrize(
    ("routes", "expected"),
    [('{"peep:match_dual_gemm": {}}', "-peep:match_dual_gemm=off"), ("", "")],
)
def test_dual_gemm_route_is_set_only_when_listed(routes, expected) -> None:
    """The retry turns the fused gate/up GEMM off when this TensorRT build has the knob."""
    config = _FakeBuilderConfig(routes)
    configure_build(config)
    assert config.build_route == expected


def test_failed_fp8_build_is_retried_without_the_fused_gate_up(monkeypatch) -> None:
    """An FP8 build that fails is built again with the build-route option; BF16 is not retried."""
    from .. import decoder_engine

    calls = []

    def fake_build(populate, dtype, profiles, *, verbose, configure=None):
        calls.append(configure)
        if configure is None:
            raise RuntimeError("TensorRT failed to build the glm_ocr engine")
        return b"plan"

    monkeypatch.setattr(decoder_engine, "build_engine", fake_build)
    config = SimpleNamespace(
        text=SimpleNamespace(head_dim=8, hidden_size=16, num_key_value_heads=1, num_hidden_layers=1)
    )
    plans = decoder_engine.build_decoder_engines(
        None, config, "bf16", 8, verbose=False, quant=DecoderFP8(scales={"x": 1.0})
    )
    assert plans == (b"plan", b"plan")
    assert calls == [None, configure_build, None, configure_build]
    calls.clear()
    with pytest.raises(RuntimeError, match="failed"):
        decoder_engine.build_decoder_engines(None, config, "bf16", 8, verbose=False)
    assert calls == [None]


def test_linear_without_scale_is_the_bf16_linear() -> None:
    """A projection without a scale uses the family linear."""
    seen = {}
    net = SimpleNamespace(linear=lambda rows, weight: seen.setdefault("plain", weight.shape))
    DecoderFP8(scales={}).linear(net, None, np.ones((8, 4), np.float32), "x")
    assert seen == {"plain": (8, 4)}


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_linear_builds_with_bf16_dequantize() -> None:
    """The Q/DQ linear builds, its Dequantize layers output bf16 and it tracks the bf16 result."""
    import torch

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    net = Net(network, trt.bfloat16)
    rows = network.add_input("rows", trt.bfloat16, (4, 64))
    weight = np.random.default_rng(2).normal(0, 0.05, (32, 64)).astype(np.float32)
    ctx = DecoderFP8(scales={"m": 3.0 / 448.0})
    out = ctx.linear(net, rows, weight, "m")
    network.mark_output(out)
    dq = [
        network.get_layer(i)
        for i in range(network.num_layers)
        if network.get_layer(i).type == trt.LayerType.DEQUANTIZE
    ]
    assert len(dq) == 2 and all(layer.get_output(0).dtype == trt.bfloat16 for layer in dq)
    assert ctx.used == ["m"]
    plan = builder.build_serialized_network(network, builder.create_builder_config())
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    x = (torch.rand(4, 64) * 2 - 1).bfloat16().cuda()
    y = torch.empty(4, 32, dtype=torch.bfloat16, device="cuda")
    context.set_tensor_address("rows", x.data_ptr())
    context.set_tensor_address(engine.get_tensor_name(1), y.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    reference = x.float() @ torch.from_numpy(weight).cuda().T
    cosine = torch.nn.functional.cosine_similarity(y.float().flatten(), reference.flatten(), dim=0)
    assert float(cosine) > 0.995
