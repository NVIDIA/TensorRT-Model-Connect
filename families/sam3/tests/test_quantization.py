# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""sam3 FP8 self-quantization of the text encoder: weight quantizer, scales, context, tool, engine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import calibrate_fp8_scales, model as model_module, quantization  # noqa: E402
from ..quantization import (  # noqa: E402
    TEXT_PROJECTIONS,
    calibrate_sam3,
    load_activation_scales,
    projection_names,
    quantize_fp8_weight,
    scale_key,
    text_module,
)

# Wide enough that FP8 weight savings dominate the per-layer Q/DQ plan overhead.
TH, TI, TL, THEADS, SEQ, VOCAB, PROJECTED = 128, 256, 2, 4, 8, 64, 32
CFG = {
    "text_hidden_size": TH,
    "text_intermediate_size": TI,
    "text_num_layers": TL,
    "text_num_heads": THEADS,
    "text_vocab_size": VOCAB,
    "text_max_position_embeddings": SEQ,
}


def _rand(rng, *shape):
    return (rng.standard_normal(shape) * 0.05).astype(np.float32)


def _tiny_text_weights(seed: int = 0) -> dict:
    """Tiny text weights in the layout the family loader produces (projections are [in, out])."""
    rng = np.random.default_rng(seed)
    text = {
        "text_model.embeddings.token_embedding.weight": _rand(rng, VOCAB, TH),
        "text_model.embeddings.position_embedding.weight": _rand(rng, SEQ, TH),
        "text_model.final_layer_norm.weight": np.ones(TH, np.float32),
        "text_model.final_layer_norm.bias": _rand(rng, TH),
        "text_projection.weight": _rand(rng, TH, PROJECTED),
    }
    for layer in range(TL):
        prefix = f"text_model.encoder.layers.{layer}"
        for norm in ("layer_norm1", "layer_norm2"):
            text[f"{prefix}.{norm}.weight"] = np.ones(TH, np.float32)
            text[f"{prefix}.{norm}.bias"] = _rand(rng, TH)
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            text[f"{prefix}.self_attn.{proj}.weight"] = _rand(rng, TH, TH)
            text[f"{prefix}.self_attn.{proj}.bias"] = _rand(rng, TH)
        text[f"{prefix}.mlp.fc1.weight"] = _rand(rng, TH, TI)
        text[f"{prefix}.mlp.fc1.bias"] = _rand(rng, TI)
        text[f"{prefix}.mlp.fc2.weight"] = _rand(rng, TI, TH)
        text[f"{prefix}.mlp.fc2.bias"] = _rand(rng, TH)
    return text


@pytest.fixture
def tiny() -> dict:
    return _tiny_text_weights()


def _all_scales(value: float = 0.02, null: tuple[str, ...] = ()):
    return {name: (None if name in null else value) for name in projection_names(CFG)}


def _use_scales(monkeypatch, scales):
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)


def test_quantize_fp8_weight_scale_and_bytes() -> None:
    """The weight scale is amax / 448 and the bytes decode back to the weight."""
    weight = np.random.default_rng(0).standard_normal((64, 128)).astype(np.float32)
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


def test_scale_key_names_the_model_config_and_weights(tiny) -> None:
    """The key holds the config values and numeric weight sums, so other weights get another key."""
    key = scale_key(CFG, tiny)
    assert key.startswith(f"sam3-text-h{TH}-l{TL}-i{TI}-n{THEADS}-v{VOCAB}-s{SEQ}-w")
    assert scale_key(CFG, _tiny_text_weights(seed=1)) != key


def test_unknown_model_config_is_refused(tiny) -> None:
    """A model config without committed scales fails and names the calibration tool."""
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        load_activation_scales(CFG, tiny)


def test_committed_scales_cover_every_projection() -> None:
    """Every committed entry has a positive scale, or null, for every projection of its blocks."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        cfg = {"text_num_layers": int(key.split("-l")[1].split("-")[0])}
        assert set(scales) == set(projection_names(cfg)), key
        assert all(value is None or value > 0 for value in scales.values()), key
        assert any(value is not None for value in scales.values()), key


def test_every_text_attention_and_mlp_linear_is_a_quantized_module() -> None:
    """qkv, the attention output projection and both MLP projections of every text block."""
    assert TEXT_PROJECTIONS == ("self_attn.qkv", "self_attn.out_proj", "mlp.fc1", "mlp.fc2")
    assert len(projection_names(CFG)) == 4 * TL


def test_context_quantizes_the_loaded_weights(tiny, monkeypatch) -> None:
    """Each module gets an FP8 weight of the loaded shape; qkv gives three, one per q, k, v."""
    _use_scales(monkeypatch, _all_scales())
    ctx = calibrate_sam3(CFG, tiny, "fp8", precision="fp32")

    assert len(ctx.scales) == 4 * TL
    qkv = ctx.scales[text_module(1, "self_attn.qkv")]
    assert qkv.input_scale == pytest.approx(0.02)
    assert len(qkv.weights) == 3
    assert all((w.in_features, w.out_features) == (TH, TH) for w in qkv.weights)
    fc1 = ctx.scales[text_module(1, "mlp.fc1")].weights[0]
    assert (fc1.in_features, fc1.out_features) == (TH, TI)
    fc2 = ctx.scales[text_module(0, "mlp.fc2")].weights[0]
    assert (fc2.in_features, fc2.out_features) == (TI, TH)

    packed, scale = quantize_fp8_weight(tiny["text_model.encoder.layers.1.self_attn.k_proj.weight"])
    assert np.array_equal(qkv.weights[1].packed, packed)
    assert qkv.weights[1].weight_scale == pytest.approx(scale)
    assert ctx.should_quantize(text_module(0, "self_attn.out_proj"))
    assert not ctx.should_quantize("text_projection")


def test_null_entry_stays_unquantized(tiny, monkeypatch) -> None:
    """A null scale (massive activation) leaves that projection unquantized on purpose."""
    _use_scales(monkeypatch, _all_scales(null=(text_module(1, "mlp.fc2"),)))
    ctx = calibrate_sam3(CFG, tiny, "fp8", precision="fp32")
    assert not ctx.should_quantize(text_module(1, "mlp.fc2"))
    assert ctx.should_quantize(text_module(0, "mlp.fc2"))
    assert len(ctx.scales) == 4 * TL - 1


def test_projection_without_a_scale_is_refused(tiny, monkeypatch) -> None:
    """A projection missing from the file fails the build and names the calibration tool."""
    scales = _all_scales()
    del scales[text_module(0, "mlp.fc2")]
    _use_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match=r"layers\.0\.mlp\.fc2.*calibrate_fp8_scales\.py"):
        calibrate_sam3(CFG, tiny, "fp8", precision="fp32")


def test_scale_for_an_unknown_projection_is_refused(tiny, monkeypatch) -> None:
    """A table with more blocks than the model is a mismatch, not a silent partial build."""
    scales = _all_scales()
    scales[text_module(9, "mlp.fc1")] = 0.02
    _use_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match=r"layers\.9\.mlp\.fc1"):
        calibrate_sam3(CFG, tiny, "fp8", precision="fp32")


def test_already_quantized_checkpoint_is_refused(tiny, monkeypatch) -> None:
    """A checkpoint that carries FP8 scales is refused instead of quantized twice."""
    tiny["text_model.encoder.layers.0.mlp.fc1.weight_scale"] = np.ones(1, dtype=np.float32)
    _use_scales(monkeypatch, _all_scales())
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_sam3(CFG, tiny, "fp8", precision="fp32")


def test_fp8_refuses_bf16(tiny, monkeypatch) -> None:
    """The family builds fp16 or fp32 text plans; FP8 follows that contract."""
    _use_scales(monkeypatch, _all_scales())
    with pytest.raises(ValueError, match="precision fp16 or fp32"):
        calibrate_sam3(CFG, tiny, "fp8", precision="bf16")


def test_fp16_plan_keeps_the_attention_output_projection(tiny, monkeypatch) -> None:
    """On the fp16 text plan out_proj stays fp16; on the fp32 plan it is FP8 too."""
    _use_scales(monkeypatch, _all_scales())
    fp16 = calibrate_sam3(CFG, tiny, "fp8", precision="fp16")
    fp32 = calibrate_sam3(CFG, tiny, "fp8", precision="fp32")
    assert quantization.UNQUANTIZED_ON_FP16 == ("self_attn.out_proj",)
    for layer in range(TL):
        assert not fp16.should_quantize(text_module(layer, "self_attn.out_proj"))
        assert fp32.should_quantize(text_module(layer, "self_attn.out_proj"))
        for stem in ("self_attn.qkv", "mlp.fc1", "mlp.fc2"):
            assert fp16.should_quantize(text_module(layer, stem))
    assert len(fp16.scales) == 3 * TL and len(fp32.scales) == 4 * TL


def test_unsupported_quantization_is_refused(tiny) -> None:
    """Only fp8 is implemented."""
    with pytest.raises(NotImplementedError, match="fp8"):
        calibrate_sam3(CFG, tiny, "nvfp4", precision="fp32")


def _request(model_dir: Path, **overrides):
    values = dict(
        dynamic_kv_cache=False,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        max_batch_size=1,
        context_parallel_size=1,
        task="text_prompted_segmentation",
        model_dir=str(model_dir),
        precision="fp32",
        max_sequence_length=None,
        quantization="fp8",
        fp32_layers=None,
        mtp_seq_len=None,
        max_prefill_tokens=None,
        tensor_parallel_size=1,
        verbose=False,
        backend="tensorrt",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class _Writer:
    """Collects what ``build`` writes."""

    def __init__(self):
        self.files = {}

    def set_header(self, **_):
        pass

    def add_bytes(self, name, data):
        self.files[name] = data

    def add_json(self, name, data):
        self.files[name] = data


def test_build_refuses_bf16(tmp_path: Path) -> None:
    """Only fp16 and fp32 plans exist, with or without FP8."""
    with pytest.raises(NotImplementedError, match="fp16 or fp32"):
        model_module.build(_request(tmp_path, precision="bf16"), _Writer())


def test_build_refuses_other_quantization(tmp_path: Path) -> None:
    """A quantization other than fp8 or none is rejected before anything is loaded."""
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        model_module.build(_request(tmp_path, quantization="nvfp4"), _Writer())


def test_build_refuses_tensor_parallelism(tmp_path: Path) -> None:
    """Tensor-parallel builds are not implemented."""
    with pytest.raises(NotImplementedError, match="single-device"):
        model_module.build(_request(tmp_path, tensor_parallel_size=2), _Writer())


class _FakeBuilderConfig:
    """Stands in for IBuilderConfig; only the attribute the build option touches."""

    profiling_verbosity = None


def test_fp8_build_keeps_layer_details_only_for_quantized_builds() -> None:
    """A quantized build asks for detailed profiling; an unquantized build is left alone."""
    quantized = _FakeBuilderConfig()
    quantization.configure_fp8_build(quantized, object())
    assert quantized.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
    plain = _FakeBuilderConfig()
    quantization.configure_fp8_build(plain, None)
    assert plain.profiling_verbosity is None


# --- calibration tool ---------------------------------------------------------------------


def test_projection_name_maps_pytorch_modules_to_scale_names() -> None:
    """q, k and v of one block share the qkv name; other modules and heads map to None."""
    name = calibrate_fp8_scales.projection_name
    prefix = "text_encoder.text_model.encoder.layers.3."
    for part in ("q_proj", "k_proj", "v_proj"):
        assert name(f"{prefix}self_attn.{part}") == text_module(3, "self_attn.qkv")
    assert name(f"{prefix}self_attn.out_proj") == text_module(3, "self_attn.out_proj")
    assert name(f"{prefix}mlp.fc2") == text_module(3, "mlp.fc2")
    assert name("vision_encoder.backbone.layers.7.mlp.fc1") is None
    assert name("detr_encoder.layers.0.mlp.fc1") is None
    assert name(f"{prefix}layer_norm1") is None
    assert name("text_projection") is None
    assert name(f"{prefix}self_attn.q_proj.input_quantizer") is None


def test_outlier_projections_become_null() -> None:
    """A scale above 20x the median of its kind is stored as null, the others are kept."""
    scales = {text_module(layer, "mlp.fc2"): 0.01 for layer in range(6)}
    scales.update({text_module(layer, "mlp.fc1"): 0.02 for layer in range(6)})
    scales[text_module(3, "mlp.fc2")] = 0.5
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == [text_module(3, "mlp.fc2")]
    assert table[text_module(3, "mlp.fc2")] is None
    assert table[text_module(2, "mlp.fc2")] == 0.01
    assert table[text_module(3, "mlp.fc1")] == 0.02


def test_calibration_prompts_are_unique_and_cover_names_and_phrases() -> None:
    """Names, adjective and context variants and noun phrases, no prompt twice."""
    prompts = calibrate_fp8_scales.calibration_prompts()
    assert len(prompts) == len(set(prompts))
    assert set(calibrate_fp8_scales.COCO_CLASSES) <= set(prompts)
    assert set(calibrate_fp8_scales.PHRASES) <= set(prompts)
    assert len(prompts) == 3 * len(calibrate_fp8_scales.COCO_CLASSES) + len(
        calibrate_fp8_scales.PHRASES
    )


def test_calibration_cli_runs_calibrate(monkeypatch) -> None:
    """The command line dispatches to calibrate with the model directory."""
    seen = {}
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda m: seen.update(c=m))
    monkeypatch.setattr("sys.argv", ["x", "calibrate", "--model-dir", "m"])
    calibrate_fp8_scales.main()
    assert seen["c"] == Path("m")


# --- engines ------------------------------------------------------------------------------


def _text_kwargs():
    return dict(
        hidden_size=TH,
        projected_size=PROJECTED,
        num_heads=THEADS,
        intermediate_size=TI,
        num_layers=TL,
        vocab_size=VOCAB,
        max_seq_len=SEQ,
        eps=1e-5,
        precision="fp32",
        hidden_act="gelu",
    )


@pytest.mark.gpu
@pytest.mark.trt
def test_dequantize_layers_output_fp16() -> None:
    """Both Dequantize layers of a projection output fp16; an fp32 input is cast to fp16 once."""
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    activation = network.add_input("x", trt.float32, (1, 8, 64))
    packed, scale = quantize_fp8_weight(
        np.random.default_rng(0).standard_normal((64, 32)).astype("f")
    )
    ctx = quantization.Sam3QuantContext(
        scales={
            "m": quantization._LayerScales(0.1, (quantization._FP8Weight(packed, scale, 64, 32),))
        }
    )
    out = ctx.matmul(network, ctx.quantize_input(network, activation, "m"), "m", 0, trt.float32)
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    types = [layer.type for layer in layers]
    assert types.count(trt.LayerType.CAST) == 2  # fp32 -> fp16 in front, fp16 -> fp32 behind
    dequantize = [layer for layer in layers if layer.type == trt.LayerType.DEQUANTIZE]
    assert len(dequantize) == 2
    assert all(layer.get_output(0).dtype == trt.float16 for layer in dequantize)
    assert out.dtype == trt.float32


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_text_engine_builds_with_fp8_weights(tiny, monkeypatch, precision) -> None:
    """The quantized text plan builds, stores FP8 weights and is smaller than the default plan."""
    from ..text_encoder_builder import build_sam3_text_encoder_engine

    _use_scales(monkeypatch, _all_scales())
    ctx = calibrate_sam3(CFG, tiny, "fp8", precision=precision)
    kwargs = dict(_text_kwargs(), precision=precision)
    plain = build_sam3_text_encoder_engine(tiny, **kwargs)
    quantized = build_sam3_text_encoder_engine(tiny, quant_ctx=ctx, **kwargs)
    # The tiny plan is mostly kernel code, so its size moves with the GPU and the tactics:
    # measured 0.75x to 0.82x for fp16 and about 0.45x for fp32. The bounds keep headroom
    # and still fail a plan that kept its weights in fp16 or fp32.
    assert len(quantized) < (0.9 if precision == "fp16" else 0.6) * len(plain)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(quantized)
    assert engine is not None
    assert {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)} == {
        "input_ids",
        "attention_mask",
        "sam3_text_features",
        "sam3_text_hidden_states",
    }
