# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Granite language model: recipe, scale file, refusals, a tiny engine."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np
import pytest

from families.granite_speech import calibrate_fp8_scales, quantization
from families.granite_speech.config import Text
from families.granite_speech.quantization import (
    ACTIVATION_SCALES_FILENAME,
    PROJECTIONS,
    build_quant_context,
    quantize_fp8_weight,
    scale_key,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text(encoding="utf-8"))
# The language model of ibm-granite/granite-4.0-1b-speech; the key ends with the sum of its final norm weight.
KEY = "granite_speech-h2048-l40-i4096-kv4-v100353-n28588.0219"
BF16_PROJECTIONS = [
    "layers.4.mlp.down_proj",
    "layers.15.mlp.gate_proj",
    "layers.15.mlp.up_proj",
    "layers.15.mlp.down_proj",
    "layers.39.mlp.down_proj",
]


def _text(layers: int = 40, hidden: int = 2048, intermediate: int = 4096, kv_heads: int = 4) -> Text:
    return Text(hidden_size=hidden, num_layers=layers, num_heads=16, num_kv_heads=kv_heads, head_dim=hidden // 16,
                intermediate_size=intermediate, vocab_size=100353, rms_norm_eps=1e-5, rope_theta=10000.0,
                max_position_embeddings=4096, embedding_multiplier=12.0, attention_multiplier=0.0078125,
                residual_multiplier=0.22, logits_scaling=8.0, eos_token_id=100257)


class _Checkpoint:
    """Small random projection weights plus a final norm whose sum is the published checkpoint's."""

    def __init__(self, text: Text, norm_sum: float = 28588.0219):
        self.text = text
        self.read: list[str] = []
        self.norm = np.full(text.hidden_size, norm_sum / text.hidden_size, np.float64)

    def tensor(self, name: str) -> np.ndarray:
        self.read.append(name)
        if name == "language_model.model.norm.weight":
            return self.norm
        seed = len(self.read)
        return np.random.default_rng(seed).standard_normal((8, 16)).astype(np.float32)


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import ml_dtypes

    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale * 2**-9)
    assert np.abs(restored).max() == pytest.approx(np.abs(weight).max())


@pytest.mark.parametrize("weight", [np.zeros((4, 16), np.float32), np.full((4, 16), np.nan, np.float32)])
def test_fp8_weight_without_a_finite_amax_is_rejected(weight):
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(weight)


def test_scale_key_names_the_model_config_and_the_checkpoint():
    assert scale_key(_text(), _Checkpoint(_text()).norm) == KEY
    assert scale_key(_text(), _Checkpoint(_text(), 28588.0).norm) != KEY
    assert scale_key(_text(layers=24), _Checkpoint(_text()).norm) != KEY


def test_scale_file_covers_every_projection_of_the_published_model():
    assert list(SCALES) == [KEY]
    entry = SCALES[KEY]
    assert list(entry) == [f"layers.{layer}.{projection}" for layer in range(40) for projection in PROJECTIONS]
    assert [name for name, value in entry.items() if value is None] == BF16_PROJECTIONS
    values = [value for value in entry.values() if value is not None]
    assert all(isinstance(value, float) and np.isfinite(value) and value > 0 for value in values)
    for layer in range(40):  # q, k and v (and gate and up) read the same input, so one amax
        assert len({entry[f"layers.{layer}.self_attn.{p}_proj"] for p in "qkv"}) == 1
        assert entry[f"layers.{layer}.mlp.gate_proj"] == entry[f"layers.{layer}.mlp.up_proj"]
    for projection in PROJECTIONS:  # every kept scale is below the 20x outlier limit of its kind
        kind = [value for name, value in entry.items() if name.endswith("." + projection) and value is not None]
        assert max(kind) < calibrate_fp8_scales.OUTLIER_RATIO * statistics.median(kind)


def test_outlier_rule_keeps_bf16_only_above_20x_the_median_of_the_kind():
    scales = {f"layers.{layer}.{projection}": 1.0 for layer in range(4) for projection in PROJECTIONS}
    scales["layers.3.mlp.down_proj"] = 21.0
    scales["layers.2.self_attn.o_proj"] = 19.0
    kept, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == ["layers.3.mlp.down_proj"]
    assert kept["layers.2.self_attn.o_proj"] == 19.0 and len(kept) == len(scales) - 1


def test_calibration_names_only_the_language_model_projections():
    for name in ("language_model.model.layers.3.mlp.down_proj", "model.language_model.layers.3.mlp.down_proj"):
        assert calibrate_fp8_scales.module_projection(name) == "layers.3.mlp.down_proj"
    assert calibrate_fp8_scales.module_projection("language_model.model.layers.12.self_attn.o_proj") == \
        "layers.12.self_attn.o_proj"
    for name in (
        "encoder.layers.3.attn.to_q",
        "projector.qformer.encoder.layer.0.attention.attention.query",
        "language_model.model.layers.3.mlp.down_proj.input_quantizer",
        "language_model.lm_head",
        "language_model.model.embed_tokens",
    ):
        assert calibrate_fp8_scales.module_projection(name) is None


def test_recipe_quantizes_every_projection_but_the_five_outliers():
    text = _text()
    ckpt = _Checkpoint(text)
    quant = build_quant_context(text, ckpt, "fp8")
    assert len(quant.weights) == 40 * 7 - 5
    assert set(quant.weights).isdisjoint(BF16_PROJECTIONS)
    for name, weight in quant.weights.items():
        assert weight.input_scale == SCALES[KEY][name]
        assert weight.packed.dtype == np.uint8 and weight.weight_scale > 0
    # Only the projection weights (and the final norm for the key) are read; outliers are not.
    assert "language_model.model.layers.4.mlp.down_proj.weight" not in ckpt.read
    assert len(ckpt.read) == 1 + 40 * 7 - 5


@pytest.mark.parametrize("broken, error", [
    (lambda entry: entry.pop("layers.3.mlp.up_proj"), "no entry"),
    (lambda entry: entry.update({"layers.3.mlp.up_proj": 0.0}), "positive"),
    (lambda entry: entry.update({"layers.3.mlp.up_proj": -1.0}), "positive"),
    (lambda entry: entry.update({"layers.3.mlp.up_proj": float("nan")}), "positive"),
    (lambda entry: entry.update({"layers.3.mlp.up_proj": float("inf")}), "positive"),
    (lambda entry: entry.update({"layers.3.mlp.up_proj": True}), "positive"),
    (lambda entry: entry.update({"layers.3.mlp.up_proj": "0.1"}), "positive"),
])
def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch, broken, error):
    entry = dict(SCALES[KEY])
    broken(entry)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda text, norm: entry)
    with pytest.raises(ValueError, match=error):
        build_quant_context(_text(), _Checkpoint(_text()), "fp8")


def test_other_configs_other_checkpoints_and_other_formats_are_rejected():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        build_quant_context(_text(layers=24), _Checkpoint(_text(layers=24)), "fp8")
    # Same config, other weights (for example a fine-tune): another final norm.
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        build_quant_context(_text(), _Checkpoint(_text(), 28000.0), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            build_quant_context(_text(), _Checkpoint(_text()), unsupported)


def test_a_quantized_checkpoint_is_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "granite_speech"}))
    quantization.reject_quantized_checkpoint(tmp_path, ["language_model.model.layers.0.mlp.up_proj.weight"])
    with pytest.raises(ValueError, match="already quantized"):
        quantization.reject_quantized_checkpoint(tmp_path, ["language_model.model.layers.0.mlp.up_proj.weight_scale"])
    for config in ({"quantization_config": {"quant_method": "fp8"}},
                   {"text_config": {"quantization_config": {"quant_method": "modelopt"}}}):
        (tmp_path / "config.json").write_text(json.dumps(config))
        with pytest.raises(ValueError, match="already quantized"):
            quantization.reject_quantized_checkpoint(tmp_path, [])
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "hf_quant_config.json").write_text("{}")
    with pytest.raises(ValueError, match="already quantized"):
        quantization.reject_quantized_checkpoint(tmp_path, [])


@pytest.mark.parametrize("change, error", [
    ({"quantization": "nvfp4"}, "quantization is none or fp8"),
    ({"quantization": "int8"}, "quantization is none or fp8"),
    ({"quantization": "fp8", "precision": "fp32"}, "needs precision bf16"),
])
def test_build_rejects_unsupported_quantization_requests(tmp_path, change, error):
    pytest.importorskip("tensorrt")
    from families.granite_speech.model import build
    from tensorrt_model_connect import BuildRequest

    request = BuildRequest(**{"model_dir": tmp_path, "output_path": tmp_path / "x.bundle", "family": "granite_speech",
                              "task": "speech_transcription", "precision": "bf16", **change})
    with pytest.raises(NotImplementedError, match=error):
        build(request, object())


def test_build_refuses_an_already_quantized_checkpoint_before_reading_weights(tmp_path, monkeypatch):
    pytest.importorskip("tensorrt")
    from families.granite_speech import model
    from tensorrt_model_connect import BuildRequest

    monkeypatch.setattr(model.config_module, "resolve", lambda directory: None)
    monkeypatch.setattr(model, "tensor_names", lambda directory: ["language_model.model.layers.0.mlp.up_proj.input_scale"])
    (tmp_path / "config.json").write_text("{}")
    request = BuildRequest(model_dir=tmp_path, output_path=tmp_path / "x.bundle", family="granite_speech",
                           task="speech_transcription", precision="bf16", quantization="fp8")
    with pytest.raises(ValueError, match="already quantized"):
        model.build(request, object())


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_decoder_has_fp8_layers_and_follows_bf16(tmp_path, monkeypatch):
    """Prefill and decode of a random 2-layer Granite decoder, BF16 against FP8 (one projection left BF16)."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    transformers = pytest.importorskip("transformers")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT build requires CUDA")
    from families.granite_speech import config as config_module
    from families.granite_speech.checkpoint import Checkpoint
    from families.granite_speech.model import _build_decoder

    cfg = transformers.GraniteSpeechConfig(
        encoder_config=dict(input_dim=160, hidden_dim=64, num_layers=1, num_heads=2, dim_head=32, context_size=8,
                            max_pos_emb=16, conv_kernel_size=15, conv_expansion_factor=2, feedforward_mult=4,
                            output_dim=11),
        projector_config=dict(model_type="blip_2_qformer", hidden_size=64, encoder_hidden_size=64,
                              num_attention_heads=4, num_hidden_layers=1, intermediate_size=128,
                              cross_attention_frequency=1, hidden_act="gelu", layer_norm_eps=1e-12,
                              use_qformer_text_input=False),
        text_config=dict(model_type="granite", hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, intermediate_size=128, vocab_size=256, max_position_embeddings=512,
                         rms_norm_eps=1e-5, embedding_multiplier=12.0, attention_multiplier=0.0625,
                         residual_multiplier=0.22, logits_scaling=8.0, eos_token_id=254, pad_token_id=253,
                         bos_token_id=254, tie_word_embeddings=False),
        audio_token_index=255, window_size=15, downsample_rate=5, has_lora_adapter=False)
    torch.manual_seed(0)
    transformers.GraniteSpeechForConditionalGeneration(cfg).save_pretrained(str(tmp_path))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({
        "feature_extractor_type": "GraniteSpeechFeatureExtractor", "projector_downsample_rate": 5,
        "projector_window_size": 15, "sampling_rate": 16000}))
    resolved = config_module.resolve(tmp_path)
    text, capacity = resolved.text, 32
    # Calibrated scales of a small run of this model: the amax of each projection input over 448.
    scales = {quantization.projection_name(layer, projection): 4.0 / 448
              for layer in range(2) for projection in PROJECTIONS}
    scales["layers.1.mlp.down_proj"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda text, norm: scales)

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    rows = 6
    ids = torch.tensor([3, 17, 42, 7, 99, 5], dtype=torch.int32, device="cuda")
    results = {}
    for quantize in (None, "fp8"):
        with Checkpoint(tmp_path, resolved) as ckpt:
            plan = _build_decoder(ckpt, resolved, trt.bfloat16, capacity, 8, False, quantize)
        engine = runtime.deserialize_cuda_engine(plan)
        info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON).lower()
        cache_k = [torch.zeros(capacity, text.kv_width, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
        cache_v = [torch.zeros_like(tensor) for tensor in cache_k]
        logits = []
        for profile, step_ids, cached in ((0, ids, 0), (1, ids[:1], rows)):
            context = engine.create_execution_context()
            stream = torch.cuda.Stream()
            context.set_optimization_profile_async(profile, stream.cuda_stream)
            new = step_ids.shape[0]
            mask = torch.zeros(new, dtype=torch.int32, device="cuda")
            audio = torch.zeros(new, text.hidden_size, dtype=torch.bfloat16, device="cuda")
            out = torch.empty(1, text.vocab_size, dtype=torch.float32, device="cuda")
            for name, tensor in (("input_ids", step_ids), ("audio_mask", mask), ("audio_embeds", audio)):
                context.set_input_shape(name, tuple(tensor.shape))
                context.set_tensor_address(name, tensor.data_ptr())
            for index in range(2):
                for kind, cache in (("key", cache_k), ("value", cache_v)):
                    context.set_input_shape(f"past_{kind}_{index}", (cached, text.kv_width))
                    context.set_tensor_address(f"past_{kind}_{index}", cache[index].data_ptr())
                    context.set_tensor_address(f"present_{kind}_{index}", cache[index][cached].data_ptr())
            context.set_tensor_address("logits", out.data_ptr())
            assert context.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
            logits.append(out[0].clone())
        results[quantize] = (logits, "fp8" in info or "e4m3" in info)
    assert results["fp8"][1] and not results[None][1], "only the FP8 plan has FP8 layers"
    for bf16, fp8 in zip(results[None][0], results["fp8"][0]):
        assert torch.isfinite(fp8).all()
        cosine = torch.nn.functional.cosine_similarity(bf16[None], fp8[None]).item()
        assert cosine > 0.98, cosine
