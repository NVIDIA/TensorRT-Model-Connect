# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bark FP8 self-quantization: weights, scales, graph wiring and the calibration tool."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import calibrate_fp8_scales, graph_ops, model  # noqa: E402
from .. import quantization as quantization_module  # noqa: E402
from ..checkpoint_mapper import WeightDict  # noqa: E402
from ..config import ModelConfig  # noqa: E402
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    STAGES,
    BarkQuantContext,
    calibrate_bark,
    configure_quantized_build,
    keep_unquantized,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

D, LAYERS, VOCAB, OUT_VOCAB, CODEBOOK, MAX_POS = 256, 2, 50, 40, 32, 64
HF_STAGE = {"semantic": "semantic", "coarse": "coarse_acoustics", "fine": "fine_acoustics"}


def _tiny_state_dict(seed: int = 0) -> dict:
    """A small random Hugging Face Bark state dict (three stages) with the real key names."""
    rng = np.random.default_rng(seed)

    def mat(*shape):
        return (rng.standard_normal(shape) * 0.05).astype(np.float32)

    sd: dict = {}
    for stage, prefix in HF_STAGE.items():
        if stage == "fine":
            for i in range(8):
                sd[f"{prefix}.input_embeds_layers.{i}.weight"] = mat(CODEBOOK, D)
            for j in range(7):
                sd[f"{prefix}.lm_heads.{j}.weight"] = mat(CODEBOOK, D)
        else:
            sd[f"{prefix}.input_embeds_layer.weight"] = mat(VOCAB, D)
            sd[f"{prefix}.lm_head.weight"] = mat(OUT_VOCAB, D)
        sd[f"{prefix}.position_embeds_layer.weight"] = mat(MAX_POS, D)
        sd[f"{prefix}.layernorm_final.weight"] = np.ones(D, dtype=np.float32)
        for i in range(LAYERS):
            hf = f"{prefix}.layers.{i}"
            sd[f"{hf}.layernorm_1.weight"] = np.ones(D, dtype=np.float32)
            sd[f"{hf}.layernorm_2.weight"] = np.ones(D, dtype=np.float32)
            sd[f"{hf}.attn.att_proj.weight"] = mat(3 * D, D)
            sd[f"{hf}.attn.out_proj.weight"] = mat(D, D)
            sd[f"{hf}.mlp.in_proj.weight"] = mat(4 * D, D)
            sd[f"{hf}.mlp.out_proj.weight"] = mat(D, 4 * D)
    return sd


def _tiny_weights(seed: int = 0) -> WeightDict:
    """The weight dict ``load_weights`` builds, from a tiny state dict."""
    sd = _tiny_state_dict(seed)
    weights = WeightDict()
    cfgs = {
        "semantic": model._detect_sub_model_config(sd, "semantic"),
        "coarse": model._detect_sub_model_config(sd, "coarse_acoustics"),
        "fine": model._detect_sub_model_config(sd, "fine_acoustics"),
    }
    for key, value in model._map_bark_decoder_weights(sd, "semantic", cfgs["semantic"]).items():
        weights[f"semantic.{key}"] = value
    for key, value in model._map_bark_decoder_weights(
        sd, "coarse_acoustics", cfgs["coarse"]
    ).items():
        weights[f"coarse.{key}"] = value
    for key, value in model._map_bark_fine_weights(sd, cfgs["fine"]).items():
        weights[key] = value
    for stage, cfg in cfgs.items():
        weights[f"_{stage}_cfg"] = cfg
    return weights


def _all_scales(weights, value: float = 0.02) -> dict[str, float]:
    return {name: value for name in projection_names(weights)}


@pytest.fixture
def tiny(monkeypatch):
    """Tiny weights with a scale for every projection in place of the committed table."""
    weights = _tiny_weights()
    scales = _all_scales(weights)
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda key: scales)
    return weights, scales


def test_fp8_weight_scale_is_amax_over_448() -> None:
    """The weight scale is amax / 448 and the bytes decode back to the weight within e4m3 error."""
    weight = np.random.default_rng(1).standard_normal((32, 16)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    decoded = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    np.testing.assert_allclose(decoded, weight, rtol=0.07, atol=scale)


def test_fp8_weight_rejects_all_zero() -> None:
    """A weight with no positive amax cannot be scaled."""
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((4, 4), dtype=np.float32))


def test_projections_are_quantized_except_attention_output(tiny) -> None:
    """q, k, v, fc1 and fc2 of every layer of every stage get a scale; w_o does not."""
    weights, scales = tiny
    ctx = calibrate_bark(weights, graph_ops, "fp8")
    assert len(ctx.scales) == len(STAGES) * LAYERS * 5
    assert set(ctx.scales) == {name for name in scales if not name.endswith(".w_o")}
    # The attention outputs follow the native fused attention, which TensorRT 11.4 cannot
    # compile with an FP8 Quantize.
    semantic = ctx.for_stage("semantic")
    assert not semantic.should_quantize("layer.0.w_o") and semantic.should_quantize("layer.0.w_q")
    # The fine engine names its weights with the stage prefix already.
    fine = ctx.for_stage("fine")
    assert fine.should_quantize("fine.layer.1.w_fc2") and not fine.should_quantize(
        "fine.layer.1.w_o"
    )
    assert semantic.has_fp8_weights
    # Stages do not leak into each other.
    assert not BarkQuantContext({"coarse.layer.0.w_q": 0.1}, graph_ops, "semantic").should_quantize(
        "layer.0.w_q"
    )


def test_unknown_stage_is_rejected(tiny) -> None:
    """Only the three Bark stages have scales."""
    weights, _ = tiny
    with pytest.raises(ValueError, match="stage"):
        calibrate_bark(weights, graph_ops, "fp8").for_stage("codec")


def test_projection_without_scale_stays_unquantized(tiny, monkeypatch) -> None:
    """A projection with no activation scale is left in fp16."""
    weights, scales = tiny
    scales = dict(scales)
    del scales["coarse.layer.0.w_fc1"]
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda key: scales)
    ctx = calibrate_bark(weights, graph_ops, "fp8")
    assert not ctx.for_stage("coarse").should_quantize("layer.0.w_fc1")
    assert ctx.for_stage("coarse").should_quantize("layer.0.w_fc2")


def test_outlier_input_scale_stays_unquantized(tiny, monkeypatch) -> None:
    """A projection whose input scale is above 20x the median scale is left in fp16."""
    weights, scales = tiny
    scales = dict(scales)
    scales["fine.layer.1.w_fc2"] = scales["fine.layer.0.w_q"] * 21.0
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda key: scales)
    ctx = calibrate_bark(weights, graph_ops, "fp8")
    assert not ctx.for_stage("fine").should_quantize("layer.1.w_fc2")
    assert ctx.for_stage("fine").should_quantize("layer.0.w_fc2")
    assert keep_unquantized({**scales, "fine.layer.1.w_fc2": scales["fine.layer.0.w_q"] * 19.0}) == set()


def test_committed_scales_have_no_outlier() -> None:
    """The committed bark-small table quantizes every listed projection (largest 19.2x)."""
    path = Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME
    for key, scales in json.loads(path.read_text(encoding="utf-8")).items():
        assert keep_unquantized(scales) == set(), key


def test_unsupported_format_is_rejected(tiny) -> None:
    """Only fp8 is implemented."""
    weights, _ = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        calibrate_bark(weights, graph_ops, "nvfp4")


def test_unknown_model_config_is_reported() -> None:
    """A model config with no committed scales raises and names the calibration tool."""
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        calibrate_bark(_tiny_weights(), graph_ops, "fp8")


def test_scale_key_names_each_stage_config() -> None:
    """The key lists hidden size and layer count of the semantic, coarse and fine stages."""
    assert scale_key(_tiny_weights()) == f"bark-s{D}x{LAYERS}-c{D}x{LAYERS}-f{D}x{LAYERS}"


def test_committed_scales_cover_every_projection() -> None:
    """Every committed model config has a scale for each projection of every layer."""
    path = Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table, "no committed activation scales"
    for key, scales in table.items():
        match = re.fullmatch(r"bark-s(\d+)x(\d+)-c(\d+)x(\d+)-f(\d+)x(\d+)", key)
        assert match, key
        values = [int(g) for g in match.groups()]
        weights = {
            f"_{stage}_cfg": {"hidden_size": values[2 * i], "num_layers": values[2 * i + 1]}
            for i, stage in enumerate(STAGES)
        }
        assert scale_key(weights) == key
        assert set(scales) == set(projection_names(weights)), key
        assert all(value > 0 for value in scales.values()), key


def test_calibration_tool_maps_modules_to_scale_names() -> None:
    """The fused attention input projection feeds q, k and v; the stages map to their names."""
    names = calibrate_fp8_scales.weight_names
    assert names("semantic.layers.3.attn.att_proj") == [
        "semantic.layer.3.w_q",
        "semantic.layer.3.w_k",
        "semantic.layer.3.w_v",
    ]
    assert names("coarse_acoustics.layers.0.mlp.in_proj") == ["coarse.layer.0.w_fc1"]
    assert names("fine_acoustics.layers.11.mlp.out_proj") == ["fine.layer.11.w_fc2"]
    assert names("fine_acoustics.layers.2.attn.out_proj") == ["fine.layer.2.w_o"]
    assert names("semantic.lm_head") == []
    assert names("codec_model.decoder.layers.0.conv") == []


def test_calibration_tool_config_key_matches_scale_key() -> None:
    """The Hugging Face config produces the same key as the loaded weights."""
    sub = SimpleNamespace(hidden_size=D, num_layers=LAYERS)
    config = SimpleNamespace(
        semantic_config=sub, coarse_acoustics_config=sub, fine_acoustics_config=sub
    )
    assert calibrate_fp8_scales.shape_key(config) == scale_key(_tiny_weights())


def test_calibration_tool_cli_parses_both_commands(monkeypatch, tmp_path: Path) -> None:
    """The calibration tool command line accepts fetch and calibrate."""
    seen = {}
    monkeypatch.setattr(
        calibrate_fp8_scales, "fetch_sentences", lambda out, n: seen.update(fetch=(out, n))
    )
    monkeypatch.setattr(
        calibrate_fp8_scales, "calibrate", lambda d, s, n: seen.update(calibrate=(d, s, n))
    )
    monkeypatch.setattr("sys.argv", ["x", "fetch", "--out", str(tmp_path / "s.txt")])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv", ["x", "calibrate", "--model-dir", str(tmp_path), "--sentences", "s.txt"]
    )
    calibrate_fp8_scales.main()
    assert seen["fetch"] == (tmp_path / "s.txt", 48)
    assert seen["calibrate"] == (tmp_path, Path("s.txt"), 0)


def test_build_requires_fp16_without_tensor_parallelism(tmp_path: Path) -> None:
    """FP8 builds refuse fp32, tensor parallelism and an already quantized checkpoint."""
    base = dict(
        mtp_seq_len=None,
        dynamic_kv_cache=False,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        max_batch_size=1,
        context_parallel_size=1,
        task="text_to_audio",
        model_dir=str(tmp_path),
        quantization="fp8",
        precision="fp16",
        fp32_layers=(),
        tensor_parallel_size=1,
        max_sequence_length=None,
    )
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "bark"}))
    for change, message in (
        ({"precision": "fp32"}, "fp16"),
        ({"tensor_parallel_size": 2}, "tensor-parallel"),
    ):
        with pytest.raises(ValueError, match=message):
            model.build(SimpleNamespace(**{**base, **change}), None)
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "bark", "quantization_config": {"quant_method": "modelopt"}})
    )
    with pytest.raises(ValueError, match="already quantized"):
        model.build(SimpleNamespace(**base), None)


class _FakeBuilderConfig:
    """Stands in for IBuilderConfig; only the attributes the build options touch."""

    def __init__(self, all_build_routes: str) -> None:
        self.all_build_routes = all_build_routes
        self.build_route = ""
        self.profiling_verbosity = None


@pytest.mark.parametrize(
    ("routes", "expected"),
    [('{"peep:match_dual_gemm": {}}', "-peep:match_dual_gemm=off"), ("", "")],
)
def test_dual_gemm_route_is_set_only_when_listed(routes: str, expected: str) -> None:
    """The FP8 build route is applied only when the TensorRT build lists the knob."""
    ctx = BarkQuantContext({"semantic.layer.0.w_fc1": 0.02}, graph_ops, "semantic")
    config = _FakeBuilderConfig(routes)
    configure_quantized_build(config, ctx)
    assert config.build_route == expected
    assert config.profiling_verbosity is not None
    unquantized = _FakeBuilderConfig(routes)
    configure_quantized_build(unquantized, None)
    assert unquantized.profiling_verbosity is None


def test_quantized_engines_build(tiny) -> None:
    """The three stage engines build with FP8 projections and are smaller than fp16."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("engine build needs a GPU")
    weights, _ = tiny
    ctx = calibrate_bark(weights, graph_ops, "fp8")
    config = ModelConfig(model_type="bark", raw={"_decoder_engine_role": "dual_profile"})
    bark = model._BarkModel()
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))

    plain = bark.build_engine(config, weights, 8, precision="fp16")
    fp8 = bark.build_engine(config, weights, 8, precision="fp16", quant_ctx=ctx)
    engine = runtime.deserialize_cuda_engine(fp8)
    names = {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)}
    assert {"logits", "present_k_0"} <= names
    assert len(fp8) < len(plain)

    plain_coarse = model._build_bark_standard_engine(
        weights, "coarse", weights["_coarse_cfg"], 8, precision="fp16", engine_role="dual_profile"
    )
    fp8_coarse = model._build_bark_standard_engine(
        weights,
        "coarse",
        weights["_coarse_cfg"],
        8,
        precision="fp16",
        engine_role="dual_profile",
        quant_ctx=ctx.for_stage("coarse"),
    )
    assert len(fp8_coarse) < len(plain_coarse)

    fine_cfg = weights["_fine_cfg"]
    plain_fine = model._build_bark_fine_engine(weights, fine_cfg, seq_length=16, precision="fp16")
    fp8_fine = model._build_bark_fine_engine(
        weights, fine_cfg, seq_length=16, precision="fp16", quant_ctx=ctx.for_stage("fine")
    )
    assert len(fp8_fine) < len(plain_fine)
