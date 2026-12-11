# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""wav2vec2 FP8 self-quantization: weights, scales, graph wiring and the calibration tool."""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import calibrate_fp8_scales, graph, model  # noqa: E402
from .. import quantization as quantization_module  # noqa: E402
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    HF_SUFFIX,
    Wav2Vec2QuantContext,
    calibrate_wav2vec2,
    configure_quantized_build,
    keep_unquantized,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

D, FFN, LAYERS, HEADS, VOCAB = 128, 256, 2, 4, 12
CONV_DIM, CONV_KERNEL, CONV_STRIDE = [32, 32], [10, 3], [5, 2]
POS_KERNEL, POS_GROUPS = 16, 16
P = "wav2vec2."
CFG = {
    "hidden_size": D,
    "num_attention_heads": HEADS,
    "num_hidden_layers": LAYERS,
    "eps": 1e-5,
    "conv_kernel": CONV_KERNEL,
    "conv_stride": CONV_STRIDE,
    "conv_dim": CONV_DIM,
    "pos_kernel": POS_KERNEL,
    "pos_groups": POS_GROUPS,
    "vocab_size": VOCAB,
    # The base-960h layout: group-normalized feature encoder without convolution bias,
    # post-norm encoder blocks.
    "conv_bias": False,
    "feat_extract_norm": "group",
    "do_stable_layer_norm": False,
}


def _tiny_weights(seed: int = 0) -> dict:
    """A small random checkpoint with the tensors ``model._load`` returns."""
    rng = np.random.default_rng(seed)

    def mat(*shape):
        return (rng.standard_normal(shape) * 0.05).astype(np.float32)

    def norm(size):
        return np.ones(size, dtype=np.float32)

    w: dict = {
        P + "feature_extractor.conv_layers.0.layer_norm.weight": norm(CONV_DIM[0]),
        P + "feature_extractor.conv_layers.0.layer_norm.bias": mat(CONV_DIM[0]),
        P + "feature_projection.layer_norm.weight": norm(CONV_DIM[-1]),
        P + "feature_projection.layer_norm.bias": mat(CONV_DIM[-1]),
        P + "feature_projection.projection.weight": mat(D, CONV_DIM[-1]),
        P + "feature_projection.projection.bias": mat(D),
        P + "encoder.pos_conv_embed.conv.weight_g": np.abs(mat(1, 1, POS_KERNEL)) + 0.5,
        P + "encoder.pos_conv_embed.conv.weight_v": mat(D, D // POS_GROUPS, POS_KERNEL),
        P + "encoder.pos_conv_embed.conv.bias": mat(D),
        P + "encoder.layer_norm.weight": norm(D),
        P + "encoder.layer_norm.bias": mat(D),
        "lm_head.weight": mat(VOCAB, D),
        "lm_head.bias": mat(VOCAB),
    }
    channels = 1
    for index, (dim, kernel) in enumerate(zip(CONV_DIM, CONV_KERNEL)):
        w[f"{P}feature_extractor.conv_layers.{index}.conv.weight"] = mat(dim, channels, kernel)
        channels = dim
    for i in range(LAYERS):
        base = f"{P}encoder.layers.{i}."
        for stem, suffix in HF_SUFFIX.items():
            out, inner = (FFN, D) if stem == "fc1" else (D, FFN) if stem == "fc2" else (D, D)
            w[f"{base}{suffix}.weight"] = mat(out, inner)
            w[f"{base}{suffix}.bias"] = mat(out)
        for name in ("layer_norm", "final_layer_norm"):
            w[f"{base}{name}.weight"], w[f"{base}{name}.bias"] = norm(D), mat(D)
    return w


def _all_scales(value: float = 0.02) -> dict[str, float]:
    return {name: value for name in projection_names(CFG)}


@pytest.fixture
def tiny(monkeypatch):
    """Tiny weights with a scale for every projection in place of the committed table."""
    weights = _tiny_weights()
    scales = _all_scales()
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


def test_every_encoder_projection_is_quantized(tiny) -> None:
    """The six projections of every layer get a scale; the CTC head and the convolutions do not."""
    weights, scales = tiny
    ctx = calibrate_wav2vec2(weights, CFG, graph, "fp8")
    assert set(ctx.scales) == set(scales)
    assert len(ctx.scales) == LAYERS * 6
    # The attention is decomposed, so its output projection is quantized as well.
    assert ctx.should_quantize("layer.0.o") and ctx.should_quantize("layer.1.fc2")
    assert ctx.has_fp8_weights
    assert not ctx.should_quantize("lm_head") and not ctx.should_quantize("feature_projection")


def test_projection_without_scale_stays_unquantized(tiny, monkeypatch) -> None:
    """A projection with no activation scale is left unquantized."""
    weights, scales = tiny
    scales = dict(scales)
    del scales["layer.0.fc1"]
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda key: scales)
    ctx = calibrate_wav2vec2(weights, CFG, graph, "fp8")
    assert not ctx.should_quantize("layer.0.fc1")
    assert ctx.should_quantize("layer.0.fc2")


def test_outlier_input_scale_stays_unquantized(tiny, monkeypatch) -> None:
    """A projection whose input scale is above 20x the median scale is not quantized."""
    weights, scales = tiny
    scales = dict(scales)
    scales["layer.1.fc2"] = scales["layer.0.q"] * 21.0
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda key: scales)
    ctx = calibrate_wav2vec2(weights, CFG, graph, "fp8")
    assert not ctx.should_quantize("layer.1.fc2")
    assert len(ctx.scales) == LAYERS * 6 - 1
    assert keep_unquantized({**scales, "layer.1.fc2": scales["layer.0.q"] * 19.0}) == set()


def test_committed_scales_have_no_outlier() -> None:
    """The committed table quantizes every projection (largest scale under 20x the median)."""
    path = Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME
    for key, scales in json.loads(path.read_text(encoding="utf-8")).items():
        assert keep_unquantized(scales) == set(), key


def test_fp8_needs_the_fp16_graph(monkeypatch, tmp_path: Path) -> None:
    """quantization=fp8 with the fp32 default precision is refused before loading weights."""
    from types import SimpleNamespace

    request = SimpleNamespace(
        task="speech_transcription", backend="trt", dynamic_kv_cache=False, max_batch_size=1,
        tensor_parallel_size=1, context_parallel_size=1, video_num_frames=None,
        image_height=None, image_width=None, quantization="fp8", fp32_layers=(),
        mtp_seq_len=None, max_prefill_tokens=None, precision="fp32", model_dir=tmp_path,
    )
    monkeypatch.setattr(model, "_load", lambda _: pytest.fail("weights must not be loaded"))
    with pytest.raises(NotImplementedError, match="use precision=fp16"):
        model.build(request, writer=None)


def test_quantized_checkpoint_is_rejected(tiny) -> None:
    """An already quantized checkpoint raises instead of being quantized twice."""
    weights, _ = tiny
    weights[f"{P}encoder.layers.0.feed_forward.intermediate_dense.weight_scale"] = np.ones(1)
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_wav2vec2(weights, CFG, graph, "fp8")


def test_unsupported_format_is_rejected(tiny) -> None:
    """Only fp8 is implemented."""
    weights, _ = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        calibrate_wav2vec2(weights, CFG, graph, "nvfp4")


def test_unknown_checkpoint_is_reported() -> None:
    """A checkpoint with no committed scales raises and names the calibration tool."""
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        calibrate_wav2vec2(_tiny_weights(), CFG, graph, "fp8")


def test_scale_key_separates_checkpoints_of_one_geometry() -> None:
    """Two checkpoints of one shape get different keys through the CTC head bias."""
    weights = _tiny_weights()
    key = scale_key(CFG, weights)
    assert re.fullmatch(rf"wav2vec2-h{D}-l{LAYERS}-v{VOCAB}-[-+0-9._]+", key)
    other = {**weights, "lm_head.bias": weights["lm_head.bias"] + 1.0}
    assert scale_key(CFG, other) != key


def test_committed_scales_cover_every_projection() -> None:
    """Every committed checkpoint has a scale for each projection of every layer."""
    path = Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table, "no committed activation scales"
    for key, scales in table.items():
        match = re.fullmatch(r"wav2vec2-h(\d+)-l(\d+)-v(\d+)-[-+0-9._]+", key)
        assert match, key
        cfg = {"hidden_size": int(match[1]), "num_hidden_layers": int(match[2])}
        assert set(scales) == set(projection_names(cfg)), key
        assert all(value > 0 for value in scales.values()), key


def test_calibration_tool_maps_module_names_to_short_names() -> None:
    """The calibration tool maps module paths of the reference model to short names."""
    name = calibrate_fp8_scales.weight_name
    layer = "wav2vec2.encoder.layers.3"
    assert name(f"{layer}.attention.k_proj") == "layer.3.k"
    assert name(f"{layer}.attention.out_proj") == "layer.3.o"
    assert name(f"{layer}.feed_forward.intermediate_dense") == "layer.3.fc1"
    assert name(f"{layer}.feed_forward.output_dense") == "layer.3.fc2"
    assert name("lm_head") is None
    assert name("wav2vec2.feature_projection.projection") is None


def test_calibration_tool_cli_parses_both_commands(monkeypatch, tmp_path: Path) -> None:
    """The calibration tool command line accepts fetch and calibrate."""
    seen = {}
    monkeypatch.setattr(
        calibrate_fp8_scales, "fetch_clips", lambda out, n: seen.update(fetch=(out, n))
    )
    monkeypatch.setattr(
        calibrate_fp8_scales, "calibrate", lambda d, c: seen.update(calibrate=(d, c))
    )
    monkeypatch.setattr("sys.argv", ["x", "fetch", "--out", str(tmp_path / "clips")])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv", ["x", "calibrate", "--model-dir", str(tmp_path), "--clips", "clips"]
    )
    calibrate_fp8_scales.main()
    assert seen["fetch"] == (tmp_path / "clips", 96)
    assert seen["calibrate"] == (tmp_path, Path("clips"))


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
    ctx = Wav2Vec2QuantContext(scales={"layer.0.fc1": 0.02}, graph=graph)
    config = _FakeBuilderConfig(routes)
    configure_quantized_build(config, ctx)
    assert config.build_route == expected
    assert config.profiling_verbosity is not None
    unquantized = _FakeBuilderConfig(routes)
    configure_quantized_build(unquantized, None)
    assert unquantized.profiling_verbosity is None


def test_quantized_engine_builds(tiny) -> None:
    """The fp16 engine builds with FP8 projections and keeps its fp32 IO."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("engine build needs a GPU")
    weights, _ = tiny
    ctx = calibrate_wav2vec2(weights, CFG, graph, "fp8")
    plain = model.build_engine(weights, CFG, max_samples=16000, precision="fp16")
    fp8 = model.build_engine(weights, CFG, max_samples=16000, precision="fp16", quant_ctx=ctx)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(fp8)
    names = {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)}
    assert {"audio", "logits"} <= names
    assert len(fp8) < len(plain)
