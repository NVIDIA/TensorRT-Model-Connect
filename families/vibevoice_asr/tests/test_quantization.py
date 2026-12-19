# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the VibeVoice-ASR decoder: recipe, scales, rejected inputs, a tiny engine."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
from types import SimpleNamespace

import numpy as np
import pytest

from families.vibevoice_asr import calibrate_scales, quantization
from families.vibevoice_asr.decoder_builder import quantized_name
from families.vibevoice_asr.quantization import (
    ACTIVATION_SCALES_FILENAME,
    PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    decoder_quantization,
    final_norm_head,
    quantize_fp8_weight,
    scale_key,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "vibevoice_asr-h3584-l28-i18944"
STEMS = tuple(stem for _, stem in PROJECTIONS)
DECODER = SimpleNamespace(hidden_size=3584, num_layers=28, intermediate_size=18944)


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(3584, np.float32)
    norm[:8] = SCALES[KEY]["final_norm_head"] if head is None else head
    return norm


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import ml_dtypes

    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale * 2**-9)


def test_a_shared_amax_sets_the_scale_and_never_clips():
    weight = np.full((4, 16), 0.5, np.float32)
    assert quantize_fp8_weight(weight, 2.0)[1] == pytest.approx(2.0 / 448)
    # An amax below the weight's own would clip it; the weight's own is used.
    assert quantize_fp8_weight(weight, 0.1)[1] == pytest.approx(0.5 / 448)


def test_fp8_weight_scale_has_a_floor_for_zero_and_tiny_weights():
    import ml_dtypes

    for weight in (np.zeros((4, 16), np.float32), np.full((4, 16), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR > 0
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        assert np.isfinite(restored).all()


def test_fp8_weight_with_a_nonfinite_value_is_rejected():
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_projection_of_the_released_model():
    assert list(SCALES) == [KEY] == [scale_key(DECODER)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == {f"layer.{layer}.{stem}" for layer in range(28) for stem in STEMS}
    for stem in STEMS:
        kind = [value for name, value in entry.items() if name.endswith("." + stem)]
        assert all(value is not None and np.isfinite(value) and value > 0 for value in kind)
        assert max(kind) < 20 * statistics.median(kind)


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    scales = {f"layer.{layer}.{stem}": 1.0 for layer in range(4) for stem in STEMS}
    scales["layer.3.w_down"] = 21.0
    scales["layer.2.w_q"] = 19.0
    kept = calibrate_scales.drop_outliers(scales)
    assert kept["layer.3.w_down"] is None
    assert kept["layer.2.w_q"] == 19.0
    assert sum(value is None for value in kept.values()) == 1


def test_module_names_map_to_scale_names():
    for module in (
        "model.language_model.layers.3.mlp.down_proj",
        "language_model.layers.3.mlp.down_proj",
        "model.language_model.model.layers.3.mlp.down_proj",
    ):
        assert calibrate_scales.projection_name(module) == "layer.3.w_down"
    for module in ("model.language_model.layers.3.mlp", "lm_head", "model.acoustic_connector.fc1"):
        assert calibrate_scales.projection_name(module) is None
    assert quantized_name("model.language_model.layers.12.self_attn.k_proj") == "layer.12.w_k"


def test_fp8_recipe_quantizes_every_decoder_projection():
    recipe = decoder_quantization(DECODER, _norm(), "fp8")
    assert recipe.input_scales == SCALES[KEY]["scales"]
    assert len(recipe.input_scales) == 7 * 28


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    for broken, error in (
        (lambda entry: entry.pop("layer.3.w_q"), "no entry"),
        (lambda entry: entry.update({"layer.3.w_q": 0.0}), "positive"),
        (lambda entry: entry.update({"layer.3.w_q": float("nan")}), "positive"),
        (lambda entry: entry.update({"layer.3.w_q": True}), "positive"),
        (lambda entry: entry.update({"layer.3.w_q": "0.1"}), "positive"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm: entry)
        with pytest.raises(ValueError, match=error):
            decoder_quantization(DECODER, _norm(), "fp8")


def test_a_null_scale_keeps_that_projection_bf16(monkeypatch):
    entry = dict(SCALES[KEY]["scales"])
    entry["layer.5.w_down"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm: entry)
    recipe = decoder_quantization(DECODER, _norm(), "fp8")
    assert not recipe.quantized("layer.5.w_down") and recipe.quantized("layer.5.w_up")


def test_other_configs_and_other_checkpoints_are_rejected():
    other = SimpleNamespace(**{**vars(DECODER), "num_layers": 24})
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(other, _norm(), "fp8")
    head = list(SCALES[KEY]["final_norm_head"])
    head[1] += 2**-6
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(DECODER, _norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(DECODER, _norm(), unsupported)


@pytest.mark.parametrize(
    "routes, route",
    [("peep:match_dual_gemm,peep:other", "-peep:match_dual_gemm=off"), ("peep:other", "")],
)
def test_fused_gate_up_kernel_is_turned_off_when_the_knob_is_listed(routes, route):
    trt = pytest.importorskip("tensorrt")

    class Config:
        all_build_routes = routes
        build_route = ""
        profiling_verbosity = None

    config = Config()
    QuantContext({}).configure(config)
    assert config.build_route == route
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


class _Weights:
    """Tiny random BF16 decoder weights by checkpoint name."""

    def __init__(self, cfg):
        import ml_dtypes

        rng = np.random.default_rng(0)
        lm = "model.language_model"
        hidden, inner, kv = cfg.hidden_size, cfg.intermediate_size, cfg.num_kv_heads * cfg.head_dim
        shapes = {
            f"{lm}.embed_tokens.weight": (cfg.vocab_size, hidden),
            f"{lm}.norm.weight": (hidden,),
        }
        shapes["lm_head.weight"] = (cfg.vocab_size, hidden)
        for layer in range(cfg.num_layers):
            prefix = f"{lm}.layers.{layer}"
            for name, shape in {
                "input_layernorm.weight": (hidden,),
                "post_attention_layernorm.weight": (hidden,),
                "self_attn.q_proj.weight": (hidden, hidden),
                "self_attn.q_proj.bias": (hidden,),
                "self_attn.k_proj.weight": (kv, hidden),
                "self_attn.k_proj.bias": (kv,),
                "self_attn.v_proj.weight": (kv, hidden),
                "self_attn.v_proj.bias": (kv,),
                "self_attn.o_proj.weight": (hidden, hidden),
                "mlp.gate_proj.weight": (inner, hidden),
                "mlp.up_proj.weight": (inner, hidden),
                "mlp.down_proj.weight": (hidden, inner),
            }.items():
                shapes[f"{prefix}.{name}"] = shape
        self.tensors = {}
        for name, shape in shapes.items():
            if name.endswith("norm.weight"):
                value = np.ones(shape, np.float32)
            elif len(shape) == 1:
                value = rng.standard_normal(shape) * 0.1
            else:
                value = rng.standard_normal(shape) / np.sqrt(shape[-1])
            self.tensors[name] = np.asarray(value).astype(ml_dtypes.bfloat16)

    def bf16(self, name, shape=None):
        value = self.tensors[name]
        assert shape is None or tuple(value.shape) == tuple(shape), name
        return value


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_decoder_has_fp8_weights_and_tracks_bf16():
    import torch
    import tensorrt as trt

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.vibevoice_asr.checkpoint import DecoderConfig
    from families.vibevoice_asr.decoder_builder import build_decoder_engine

    cfg = DecoderConfig(
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        vocab_size=64,
        rms_norm_eps=1e-6,
        rope_theta=1e6,
        max_position_embeddings=1024,
    )
    weights = _Weights(cfg)
    capacity, ids = 512, [5, 17, 3, 9]
    recipe = QuantContext({f"layer.{layer}.{stem}": 0.02 for layer in range(2) for stem in STEMS})
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    stream = torch.cuda.current_stream()
    logits = {}
    for name, quant in (("bf16", None), ("fp8", recipe)):
        plan = build_decoder_engine(
            cfg, weights, capacity=capacity, max_prefill_rows=8, quant=quant
        )
        engine = runtime.deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        context.set_optimization_profile_async(0, stream.cuda_stream)
        tensors = {
            "input_ids": torch.tensor(ids, dtype=torch.int32, device="cuda"),
            "audio_embeds": torch.zeros(len(ids), 64, dtype=torch.bfloat16, device="cuda"),
            "audio_mask": torch.zeros(len(ids), dtype=torch.int32, device="cuda"),
            "cache_write_index": torch.zeros(1, dtype=torch.int32, device="cuda"),
        }
        for layer in range(2):
            for kind in ("k", "v"):
                tensors[f"cache_{kind}_{layer}"] = torch.zeros(
                    1, 2, capacity, 16, dtype=torch.float32, device="cuda"
                )
        for key, tensor in tensors.items():
            context.set_input_shape(key, tuple(tensor.shape))
            context.set_tensor_address(key, tensor.data_ptr())
            if key.startswith("cache_"):
                context.set_tensor_address(key.replace("cache_", "present_"), tensor.data_ptr())
        output = torch.empty(1, 64, dtype=torch.float32, device="cuda")
        context.set_tensor_address("logits", output.data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
        torch.cuda.synchronize()
        info = (
            engine.create_engine_inspector()
            .get_engine_information(trt.LayerInformationFormat.JSON)
            .lower()
        )
        assert ("fp8" in info or "e4m3" in info) == (name == "fp8"), name
        logits[name] = output.reshape(-1)
    assert torch.isfinite(logits["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(logits["fp8"], logits["bf16"], dim=0)
    assert cosine > 0.95, float(cosine)
