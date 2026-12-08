# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Marian FP8 self-quantization: weight quantizer, scale lookup, context build, engine build."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")
torch = pytest.importorskip("torch")

from .. import calibrate_fp8_scales, graph_ops, model, quantization  # noqa: E402
from ..config import ModelConfig  # noqa: E402
from ..quantization import (  # noqa: E402
    DECODER_STEMS,
    ENCODER_STEMS,
    MarianQuantContext,
    calibrate_marian_fp8,
    configure_fp8_build,
    load_activation_scales,
    projection_names,
    quantize_fp8_weight,
    scale_key,
    weights_fingerprint,
)

# Wide enough that FP8 weight savings dominate the per-layer Q/DQ plan overhead.
D, FFN, VOCAB, POSITIONS, LAYERS, HEADS = 256, 1024, 64, 32, 2, 4


def _write_checkpoint(path: Path, seed: int = 0) -> ModelConfig:
    """Write a random tiny Marian checkpoint (HF tensor names) and return its config."""
    rng = np.random.default_rng(seed)

    def w(*shape):
        return torch.from_numpy(rng.standard_normal(shape).astype(np.float32) * 0.05)

    t = {"final_logits_bias": torch.zeros(1, VOCAB)}

    def norm(prefix: str) -> None:
        t[f"{prefix}.weight"] = torch.ones(D)
        t[f"{prefix}.bias"] = torch.zeros(D)

    def attention(prefix: str) -> None:
        for proj in ("q", "k", "v", "out"):
            t[f"{prefix}.{proj}_proj.weight"] = w(D, D)
            t[f"{prefix}.{proj}_proj.bias"] = w(D)

    for side in ("encoder", "decoder"):
        t[f"model.{side}.embed_tokens.weight"] = w(VOCAB, D)
        t[f"model.{side}.embed_positions.weight"] = w(POSITIONS, D)
        for i in range(LAYERS):
            layer = f"model.{side}.layers.{i}"
            attention(f"{layer}.self_attn")
            norm(f"{layer}.self_attn_layer_norm")
            norm(f"{layer}.final_layer_norm")
            t[f"{layer}.fc1.weight"], t[f"{layer}.fc1.bias"] = w(FFN, D), w(FFN)
            t[f"{layer}.fc2.weight"], t[f"{layer}.fc2.bias"] = w(D, FFN), w(D)
            if side == "decoder":
                attention(f"{layer}.encoder_attn")
                norm(f"{layer}.encoder_attn_layer_norm")

    torch.save(t, path / "pytorch_model.bin")
    (path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "marian",
                "architectures": ["MarianMTModel"],
                "d_model": D,
                "vocab_size": VOCAB,
                "encoder_layers": LAYERS,
                "decoder_layers": LAYERS,
                "encoder_attention_heads": HEADS,
                "decoder_attention_heads": HEADS,
                "encoder_ffn_dim": FFN,
                "decoder_ffn_dim": FFN,
                "max_position_embeddings": POSITIONS,
                "activation_function": "swish",
                "scale_embedding": True,
                "pad_token_id": VOCAB - 1,
                "eos_token_id": 0,
                "decoder_start_token_id": VOCAB - 1,
            }
        ),
        encoding="utf-8",
    )
    return ModelConfig.from_dir(path)


def _load(path: Path, seed: int = 0):
    """Write a tiny checkpoint and return its config and loaded weights."""
    config = _write_checkpoint(path, seed)
    config.raw["_model_dir"] = str(path)
    return config, model._MarianModel().load_weights(str(path), config)


def _activation_scales(config, skip: tuple[str, ...] = (), null: tuple[str, ...] = ()) -> dict:
    """Return one activation scale per quantized projection of the tiny model."""
    return {
        name: None if name in null else 0.02
        for name in projection_names(config)
        if name not in skip
    }


@pytest.fixture
def tiny(tmp_path: Path, monkeypatch):
    """Tiny checkpoint plus an activation-scale table that covers every projection."""
    config, weights = _load(tmp_path)
    monkeypatch.setattr(
        quantization, "load_activation_scales", lambda cfg, w: _activation_scales(cfg)
    )
    return tmp_path, config, weights


def test_quantize_fp8_weight_scale_and_bytes() -> None:
    """The weight scale is amax / 448 and the bytes decode back to the weight."""
    weight = np.random.default_rng(1).standard_normal((64, 128)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() * 0.07  # e4m3 half-step


def test_quantize_fp8_weight_never_overflows_to_nan() -> None:
    """Values at the scale boundary clip to the largest finite fp8 value."""
    packed, _ = quantize_fp8_weight(np.full((4, 4), 3.0, dtype=np.float32))
    assert not np.isnan(packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)).any()


def test_quantize_fp8_weight_rejects_zero_tensor() -> None:
    """An all-zero weight has no usable scale and is refused."""
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((2, 2), dtype=np.float32))


def test_scale_key_names_the_model_config_and_the_weights(tmp_path: Path) -> None:
    """The key holds the model config and a fingerprint that tells checkpoints apart."""
    (tmp_path / "a").mkdir()
    config, weights = _load(tmp_path / "a")
    assert scale_key(config, weights) == (
        f"marian-h{D}-e{LAYERS}-d{LAYERS}-i{FFN}-{weights_fingerprint(weights)}"
    )
    assert len(weights_fingerprint(weights)) == 12
    (tmp_path / "b").mkdir()
    _, other = _load(tmp_path / "b", seed=1)
    assert weights_fingerprint(other) != weights_fingerprint(weights)


def test_unknown_checkpoint_is_refused_and_names_the_tool(tmp_path: Path) -> None:
    """A checkpoint without committed scales fails with a clear error."""
    config, weights = _load(tmp_path)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        load_activation_scales(config, weights)


def test_committed_scales_cover_every_quantized_projection() -> None:
    """Every committed checkpoint has a positive scale, or null, for every quantized projection."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table, "no committed activation scales"
    for key, scales in table.items():
        hidden, enc, dec, ffn = (int(part[1:]) for part in key.split("-")[1:5])
        config = ModelConfig(
            model_type="marian",
            hidden_size=hidden,
            raw={"encoder_layers": enc, "decoder_layers": dec, "encoder_ffn_dim": ffn},
        )
        assert set(scales) == set(projection_names(config)), key
        assert all(value is None or value > 0 for value in scales.values()), key


def test_attention_output_projections_are_not_in_the_quantized_set() -> None:
    """w_o and cross_w_o stay unquantized (TensorRT 11.4 cannot compile FP8 after attention)."""
    assert ENCODER_STEMS == ("w_q", "w_k", "w_v", "w_fc1", "w_fc2")
    assert "w_o" not in DECODER_STEMS and "cross_w_o" not in DECODER_STEMS
    assert {"cross_w_q", "cross_w_k", "cross_w_v"} <= set(DECODER_STEMS)


def test_context_quantizes_the_loaded_weights(tiny) -> None:
    """Encoder, decoder self-attention, cross-attention and MLP projections get FP8 weights."""
    _, config, weights = tiny
    ctx = calibrate_marian_fp8(config, weights, graph_ops)
    assert len(ctx.scales) == LAYERS * (len(ENCODER_STEMS) + len(DECODER_STEMS))
    for name in ("enc_layer.0.w_q", "layer.1.cross_w_k", "layer.1.w_fc2", "enc_layer.1.w_fc1"):
        assert ctx.should_quantize(name)
    for name in ("enc_layer.0.w_o", "layer.0.w_o", "layer.0.cross_w_o"):
        assert not ctx.should_quantize(name)
    entry = ctx.scales["enc_layer.1.w_fc1"]
    assert (entry.weight.out_features, entry.weight.in_features) == (FFN, D)
    packed, scale = quantize_fp8_weight(np.asarray(weights["enc_layer.1.w_fc1"]).T)
    assert np.array_equal(entry.weight.packed, packed)
    assert entry.weight.weight_scale == pytest.approx(scale)
    assert entry.input_scale == pytest.approx(0.02)
    assert ctx.has_fp8_weights


def test_null_scale_leaves_a_projection_unquantized(tmp_path: Path, monkeypatch) -> None:
    """A null entry (massive activation) stays unquantized on purpose; the others are quantized."""
    config, weights = _load(tmp_path)
    monkeypatch.setattr(
        quantization,
        "load_activation_scales",
        lambda cfg, w: _activation_scales(cfg, null=("enc_layer.1.w_fc2",)),
    )
    ctx = calibrate_marian_fp8(config, weights, graph_ops)
    assert not ctx.should_quantize("enc_layer.1.w_fc2")
    assert ctx.should_quantize("enc_layer.0.w_fc2")
    assert len(ctx.scales) == LAYERS * (len(ENCODER_STEMS) + len(DECODER_STEMS)) - 1


def test_projection_without_a_scale_is_refused(tmp_path: Path, monkeypatch) -> None:
    """A projection without a scale fails the build and names the projection and the tool."""
    config, weights = _load(tmp_path)
    monkeypatch.setattr(
        quantization,
        "load_activation_scales",
        lambda cfg, w: _activation_scales(cfg, skip=("layer.0.cross_w_v",)),
    )
    with pytest.raises(ValueError, match=r"layer\.0\.cross_w_v.*calibrate_fp8_scales\.py"):
        calibrate_marian_fp8(config, weights, graph_ops)


def test_scale_for_an_unquantized_projection_is_refused(tmp_path: Path, monkeypatch) -> None:
    """A scale for an attention output projection (not quantized) points at a stale scale file."""
    config, weights = _load(tmp_path)
    scales = _activation_scales(config)
    scales["layer.0.cross_w_o"] = 0.02
    monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, w: scales)
    with pytest.raises(ValueError, match=r"layer\.0\.cross_w_o.*calibrate_fp8_scales\.py"):
        calibrate_marian_fp8(config, weights, graph_ops)


def test_already_quantized_checkpoint_is_refused(tiny) -> None:
    """A checkpoint that carries FP8 scales or a quantization_config is not quantized twice."""
    _, config, weights = tiny
    weights["enc_layer.0.fc1.weight_scale"] = np.ones(1, dtype=np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_marian_fp8(config, weights, graph_ops)
    del weights["enc_layer.0.fc1.weight_scale"]
    config.raw["quantization_config"] = {"quant_method": "fp8"}
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_marian_fp8(config, weights, graph_ops)


class _FakeBuilderConfig:
    """Stands in for IBuilderConfig; only the attributes the build options touch."""

    def __init__(self, all_build_routes: str = "") -> None:
        self.all_build_routes = all_build_routes
        self.build_route = ""
        self.profiling_verbosity = None


@pytest.mark.parametrize(
    ("routes", "expected"),
    [('{"peep:match_dual_gemm": {}}', "-peep:match_dual_gemm=off"), ("", "")],
)
def test_fp8_build_options(routes: str, expected: str) -> None:
    """The dual-GEMM route is set only when listed; an unquantized build changes nothing."""
    ctx = MarianQuantContext(scales={"layer.0.w_fc1": object()}, graph_ops=graph_ops)
    config = _FakeBuilderConfig(routes)
    configure_fp8_build(config, ctx)
    assert config.build_route == expected
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
    unquantized = _FakeBuilderConfig(routes)
    configure_fp8_build(unquantized, None)
    assert unquantized.build_route == "" and unquantized.profiling_verbosity is None


def test_unquantized_projection_is_the_plain_constant_matmul(monkeypatch) -> None:
    """Without a context every projection is the unchanged constant matmul."""
    calls = []
    monkeypatch.setattr(
        graph_ops, "add_matmul_rhs_constant", lambda *args, **kwargs: calls.append(args) or "plain"
    )
    weights = {"layer.0.w_q": "w"}
    assert model._project("net", "x", 4, 8, weights, "layer.0.w_q", np.float16, None) == "plain"
    assert calls == [("net", "x", 4, 8, "w")]


def test_quantized_projection_routes_through_the_context() -> None:
    """With a context the projection goes through ``maybe_quantized_matmul`` with its name."""
    seen = []

    class _Ctx:
        def maybe_quantized_matmul(self, network, lhs, lhs_w, rhs_w, weights, name, dtype):
            seen.append(name)
            return "quantized"

    weights = {"enc_layer.0.w_fc1": "w", "layer.0.cross_w_k": "w"}
    for name in weights:
        assert model._project("net", "x", 4, 8, weights, name, np.float16, _Ctx()) == "quantized"
    assert seen == ["enc_layer.0.w_fc1", "layer.0.cross_w_k"]


def _fp8_layers(plan: bytes) -> list[dict]:
    """Return the layers of a plan whose information names an e4m3 tensor."""
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    info = json.loads(
        engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    )
    layers = [layer for layer in info.get("Layers", []) if isinstance(layer, dict)]
    return [layer for layer in layers if "e4m3" in json.dumps(layer).lower()]


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_quantized_engines_build(tiny, precision: str) -> None:
    """Encoder and decoder build with FP8 layers, keep their I/O and are smaller than unquantized."""
    if not torch.cuda.is_available():
        pytest.skip("engine build needs a GPU")
    path, config, weights = tiny
    ctx = calibrate_marian_fp8(config, weights, graph_ops)
    marian = model._MarianModel()
    plain_decoder = marian.build_engine(config, weights, 8, precision=precision)
    plain_encoder = marian.build_vision_engine(str(path), config, weights, precision=precision)
    fp8_decoder = marian.build_engine(config, weights, 8, precision=precision, quant_ctx=ctx)
    fp8_encoder = marian.build_vision_engine(
        str(path), config, weights, precision=precision, quant_ctx=ctx
    )

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    for plain, quantized in ((plain_decoder, fp8_decoder), (plain_encoder, fp8_encoder)):
        a = runtime.deserialize_cuda_engine(plain)
        b = runtime.deserialize_cuda_engine(quantized)
        names = [b.get_tensor_name(i) for i in range(b.num_io_tensors)]
        assert names == [a.get_tensor_name(i) for i in range(a.num_io_tensors)]
        assert len(quantized) < len(plain)
        assert _fp8_layers(quantized)
        assert not _fp8_layers(plain)
    decoder = runtime.deserialize_cuda_engine(fp8_decoder)
    names = {decoder.get_tensor_name(i) for i in range(decoder.num_io_tensors)}
    assert {"token_id", "logits", "present_k_0", "cross_k_0", "encoder_mask"} <= names


def _build_request(model_dir: Path, **updates):
    """Return a minimal build request for the build-time refusal tests."""
    request = SimpleNamespace(
        dynamic_kv_cache=False,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        max_batch_size=1,
        context_parallel_size=1,
        task="text_generation",
        model_dir=model_dir,
        precision="fp16",
        max_sequence_length=16,
        tensor_parallel_size=1,
        quantization="fp8",
        fp32_layers=None,
        mtp_seq_len=None,
        max_prefill_tokens=None,
        verbose=False,
        backend="trt",
    )
    for key, value in updates.items():
        setattr(request, key, value)
    return request


def test_build_requires_calibrated_scales_for_fp8(tmp_path: Path) -> None:
    """quantization=fp8 on a checkpoint without committed scales fails before any engine build."""
    _write_checkpoint(tmp_path)
    with pytest.raises(NotImplementedError, match="no calibrated FP8 activation scales"):
        model.build(_build_request(tmp_path), writer=None)


def test_build_refuses_other_quantization_modes(tmp_path: Path) -> None:
    """Quantization modes other than fp8 are refused loudly."""
    _write_checkpoint(tmp_path)
    with pytest.raises(NotImplementedError, match="quantization='nvfp4'"):
        model.build(_build_request(tmp_path, quantization="nvfp4"), writer=None)


def test_build_refuses_fp8_with_tensor_parallelism(tmp_path: Path) -> None:
    """The tensor-parallel decoder has no FP8 path; the request is refused."""
    _write_checkpoint(tmp_path)
    request = _build_request(tmp_path, tensor_parallel_size=2, precision="fp32")
    with pytest.raises(NotImplementedError, match="tensor-parallel builds do not support FP8"):
        model.build(request, writer=None)


def test_build_refuses_a_prequantized_checkpoint_config(tmp_path: Path) -> None:
    """A config.json with a quantization_config is refused before any weight is read."""
    _write_checkpoint(tmp_path)
    raw = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    raw["quantization_config"] = {"quant_method": "fp8"}
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="already quantized"):
        model.build(_build_request(tmp_path), writer=None)


def test_calibration_tool_maps_module_names_to_weight_names() -> None:
    """The calibration tool maps HF module paths to internal weight names."""
    name = calibrate_fp8_scales.weight_name
    assert name("model.encoder.layers.3.self_attn.q_proj") == "enc_layer.3.w_q"
    assert name("model.encoder.layers.0.fc1") == "enc_layer.0.w_fc1"
    assert name("model.decoder.layers.2.self_attn.k_proj") == "layer.2.w_k"
    assert name("model.decoder.layers.2.encoder_attn.v_proj") == "layer.2.cross_w_v"
    assert name("model.decoder.layers.5.fc2") == "layer.5.w_fc2"
    assert name("model.encoder.layers.3.self_attn.out_proj") is None
    assert name("model.decoder.layers.3.encoder_attn.out_proj") is None
    assert name("model.decoder.layers.2.fc2.base") is None
    assert name("lm_head") is None


def test_calibration_tool_leaves_massive_activations_out() -> None:
    """A projection whose scale is far above the median of its kind is left unquantized."""
    scales = {f"layer.{i}.w_fc2": 1.0 for i in range(5)}
    scales.update({f"enc_layer.{i}.w_fc2": 100.0 for i in range(5)})
    scales["layer.2.w_fc2"] = 50.0
    kept, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == ["layer.2.w_fc2"]
    assert len(kept) == 9


def test_calibration_tool_takes_the_source_side() -> None:
    """Calibration rows are the non-empty source-side sentences, in order."""
    pairs = [{"ru": f"предложение {i}", "en": f"sentence {i}"} for i in range(3)]
    pairs.insert(1, {"ru": "x", "en": "  "})
    rows = calibrate_fp8_scales.sentence_rows(pairs, "en", 2)
    assert rows == [{"text": "sentence 0"}, {"text": "sentence 1"}]


def test_calibration_tool_refuses_a_source_outside_the_pair(tmp_path: Path) -> None:
    """The source language must be one side of the WMT16 pair."""
    with pytest.raises(ValueError, match="not a side"):
        calibrate_fp8_scales.fetch_sentences(tmp_path / "s.jsonl", "ru-en", "de", 4)


def test_calibration_tool_cli_parses_both_commands(monkeypatch, tmp_path: Path) -> None:
    """The calibration tool command line accepts fetch and calibrate."""
    seen = {}
    monkeypatch.setattr(
        calibrate_fp8_scales,
        "fetch_sentences",
        lambda out, pair, source, n: seen.update(fetch=(out, pair, source, n)),
    )
    monkeypatch.setattr(
        calibrate_fp8_scales, "calibrate", lambda d, s, n: seen.update(calibrate=(d, s, n))
    )
    monkeypatch.setattr("sys.argv", ["x", "fetch", "--out", str(tmp_path / "s.jsonl")])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv", ["x", "calibrate", "--model-dir", str(tmp_path), "--sentences", "s.jsonl"]
    )
    calibrate_fp8_scales.main()
    assert seen["fetch"] == (tmp_path / "s.jsonl", "ru-en", "en", 512)
    assert seen["calibrate"] == (tmp_path, Path("s.jsonl"), 128)
