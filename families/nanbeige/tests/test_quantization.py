# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Nanbeige decoder: recipe, scales, rejected inputs, tiny engines."""

import json
from pathlib import Path
import statistics
from types import SimpleNamespace

import numpy as np
import pytest

from families.nanbeige import calibrate_scales, quantization
from families.nanbeige.config import read_config
from families.nanbeige.quantization import (
    ACTIVATION_SCALES_FILENAME,
    PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    decoder_quantization,
    final_norm_head,
    quantize_fp8_weight,
    scale_key,
    scale_name,
)


SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "nanbeige-h3072-l22-x2-i10752"
STEMS = tuple(stem for _, stem in PROJECTIONS)
# Massive-activation inputs (above 20x the median of their kind) that stay BF16.
OUTLIERS = {scale_name(loop, layer, "w_down") for loop in range(2) for layer in (1, 21)}


def _raw_config(**overrides):
    data = {
        "model_type": "nanbeige",
        "architectures": ["NanbeigeForCausalLM"],
        "hidden_size": 3072,
        "intermediate_size": 10752,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_hidden_layers": 22,
        "num_loops": 2,
        "loop_loss_weights": [],
        "vocab_size": 166144,
        "max_position_embeddings": 524288,
        "bos_token_id": 166100,
        "eos_token_id": 166101,
        "rms_norm_eps": 1e-5,
        "rope_theta": 120000000,
        "tie_word_embeddings": False,
        "skip_loop_final_norm": False,
    }
    data.update(overrides)
    return data


NANBEIGE_3B = read_config(_raw_config(), 4096)


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(3072, np.float32)
    norm[:8] = SCALES[KEY]["final_norm_head"] if head is None else head
    return norm


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import ml_dtypes

    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(ml_dtypes.bfloat16)
    reference = weight.astype(np.float32)
    for stored in (weight, weight.view(np.uint16)):
        packed, scale = quantize_fp8_weight(stored)
        assert packed.dtype == np.uint8 and packed.shape == weight.shape
        assert scale == pytest.approx(float(np.abs(reference).max()) / 448)
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
        np.testing.assert_allclose(restored, reference, rtol=2**-4, atol=scale * 2**-9)


def test_fp8_weight_scale_has_a_floor_for_zero_and_tiny_weights():
    import ml_dtypes

    for weight in (np.zeros((4, 16), np.float32), np.full((4, 16), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR > 0
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        assert np.isfinite(restored).all()
        np.testing.assert_allclose(restored, weight, atol=WEIGHT_SCALE_FLOOR)


def test_fp8_weight_with_a_nonfinite_value_is_rejected():
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_final_norm_head_reads_bf16_bits():
    import ml_dtypes

    values = np.array([1.5, -0.25, 3.0, 0.125, 2.0, 1.0, 0.5, 4.0, 9.0], np.float32)
    bits = values.astype(ml_dtypes.bfloat16).view(np.uint16)
    assert final_norm_head(bits) == final_norm_head(values) == values[:8].tolist()


def test_scale_file_covers_every_projection_pass_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(NANBEIGE_3B)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == {
        scale_name(loop, layer, stem) for loop in range(2) for layer in range(22) for stem in STEMS
    }
    assert {name for name, value in entry.items() if value is None} == OUTLIERS
    kept = {name: value for name, value in entry.items() if value is not None}
    assert all(np.isfinite(value) and value > 0 for value in kept.values())
    for stem in STEMS:
        kind = [value for name, value in kept.items() if name.endswith("." + stem)]
        assert max(kind) < 20 * statistics.median(kind)


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    scales = {scale_name(0, layer, stem): 1.0 for layer in range(4) for stem in STEMS}
    scales[scale_name(0, 3, "w_down")] = 21.0
    scales[scale_name(0, 2, "w_q")] = 19.0
    kept = calibrate_scales.drop_outliers(scales)
    assert kept[scale_name(0, 3, "w_down")] is None
    assert kept[scale_name(0, 2, "w_q")] == 19.0
    assert sum(value is None for value in kept.values()) == 1


def test_calibration_names_and_samples():
    name = calibrate_scales.projection_name
    assert name("model.layers.3.mlp.down_proj", 1) == "loop.1.layer.3.w_down"
    assert name("model.layers.12.mlp.gate_proj", 0) == "loop.0.layer.12.w_gate"
    for module in (
        "model.layers.12.self_attn.q_proj",
        "model.layers.12.self_attn.o_proj",
        "model.layers.3.mlp.down_proj.weight",
        "model.layers.3.input_layernorm",
        "lm_head",
        "model.embed_tokens",
    ):
        assert name(module, 0) is None

    class Tokenizer:
        def __call__(self, text, add_special_tokens):
            return SimpleNamespace(input_ids=[int(add_special_tokens), len(text)])

        def apply_chat_template(self, turns, tokenize):
            assert tokenize is False
            return "|".join(f"{turn['role']}:{turn['content']}" for turn in turns)

    assert calibrate_scales.render(Tokenizer(), {"text": "plain"}) == [1, 5]
    sample = {"messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": "a"}]}
    assert calibrate_scales.render(Tokenizer(), sample) == [0, len("user:Continue.|assistant:a")]


def test_fp8_recipe_quantizes_the_mlp_of_every_pass_but_the_outliers():
    recipe = decoder_quantization(NANBEIGE_3B, _norm(), "fp8")
    expected = {k: v for k, v in SCALES[KEY]["scales"].items() if k not in OUTLIERS}
    assert recipe.input_scales == expected
    assert STEMS == ("w_gate", "w_up", "w_down")
    assert len(recipe.input_scales) == 3 * 22 * 2 - len(OUTLIERS)
    assert recipe.num_loops == 2
    for layer in range(22):
        for stem in STEMS:
            bf16 = stem == "w_down" and layer in (1, 21)
            assert recipe.every_pass_quantized(layer, stem) is not bf16


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    target = scale_name(1, 3, "w_up")
    for broken, error in (
        (lambda entry: entry.pop(target), "no entry"),
        (lambda entry: entry.update({target: 0.0}), "positive"),
        (lambda entry: entry.update({target: float("inf")}), "positive"),
        (lambda entry: entry.update({target: True}), "positive"),
        (lambda entry: entry.update({target: "0.1"}), "positive"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm: entry)
        with pytest.raises(ValueError, match=error):
            decoder_quantization(NANBEIGE_3B, _norm(), "fp8")
    entry = dict(SCALES[KEY]["scales"], **{target: None})
    monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm: entry)
    recipe = decoder_quantization(NANBEIGE_3B, _norm(), "fp8")
    assert target not in recipe.input_scales
    assert not recipe.every_pass_quantized(3, "w_up")
    assert recipe.every_pass_quantized(3, "w_gate")


def test_other_configs_and_other_checkpoints_are_rejected():
    other = read_config(_raw_config(num_hidden_layers=16), 4096)
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(other, _norm(), "fp8")
    single_loop = read_config(_raw_config(num_loops=1), 4096)
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(single_loop, _norm(), "fp8")
    head = list(SCALES[KEY]["final_norm_head"])
    head[2] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(NANBEIGE_3B, _norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(NANBEIGE_3B, _norm(), unsupported)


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
        builder_optimization_level = 1

    config = Config()
    QuantContext({}).configure(config)
    assert config.build_route == route
    assert config.builder_optimization_level == 3
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


def _tiny(capacity):
    import torch

    from families.nanbeige.config import tensor_shapes

    cfg = read_config(
        _raw_config(
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            num_hidden_layers=2,
            vocab_size=64,
            max_position_embeddings=128,
            bos_token_id=1,
            eos_token_id=2,
            rope_theta=10000.0,
        ),
        capacity,
    )
    rng = torch.Generator().manual_seed(2026)
    weights = {}
    for name, shape in tensor_shapes(cfg).items():
        if name.endswith("norm.weight"):
            value = 1.0 + 0.05 * torch.randn(shape, generator=rng)
        else:
            value = torch.randn(shape, generator=rng) / shape[-1] ** 0.5
        weights[name] = value.to(torch.bfloat16).view(torch.uint16).numpy()
    return cfg, weights


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engine_has_fp8_weights_and_tracks_bf16(monkeypatch):
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.nanbeige.graph import build_engine

    capacity, rows = 32, 5
    cfg, weights = _tiny(capacity)
    scales = {
        scale_name(loop, layer, stem): 0.02
        for loop in range(2)
        for layer in range(2)
        for stem in STEMS
    }
    scales[scale_name(1, 1, "w_down")] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda c, norm: scales)
    recipe = decoder_quantization(cfg, weights["model.norm.weight"], "fp8")
    assert len(recipe.input_scales) == 11
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    stream = torch.cuda.current_stream()
    kv_shape = (1, cfg.kv_heads, capacity, cfg.head_dim)
    logits = {}
    for name, quant in (("bf16", None), ("fp8", recipe)):
        engine = runtime.deserialize_cuda_engine(build_engine(cfg, weights, False, quant))
        context = engine.create_execution_context()
        context.set_optimization_profile_async(0, stream.cuda_stream)
        tensors = {
            "token_id": torch.tensor([5, 17, 42, 9, 3], dtype=torch.int32, device="cuda"),
            "position_id": torch.arange(rows, dtype=torch.int32, device="cuda"),
            "cache_write_indices": torch.zeros(1, dtype=torch.int32, device="cuda"),
            "key_value_lengths": torch.full((1,), rows, dtype=torch.int32, device="cuda"),
            "key_positions": torch.arange(capacity, dtype=torch.int32, device="cuda"),
            "logits": torch.empty(1, cfg.vocab, dtype=torch.float32, device="cuda"),
        }
        for layer in range(cfg.kv_layers):
            for kind in ("k", "v"):
                cache = torch.zeros(kv_shape, dtype=torch.bfloat16, device="cuda")
                tensors[f"cache_{kind}_{layer}"] = tensors[f"present_{kind}_{layer}"] = cache
        for key in ("token_id", "position_id", "key_positions"):
            context.set_input_shape(key, tuple(tensors[key].shape))
        for key, tensor in tensors.items():
            context.set_tensor_address(key, tensor.data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
        torch.cuda.synchronize()
        info = (
            engine.create_engine_inspector()
            .get_engine_information(trt.LayerInformationFormat.JSON)
            .lower()
        )
        assert ("fp8" in info or "e4m3" in info) == (name == "fp8"), name
        logits[name] = tensors["logits"].reshape(-1).clone()
    assert torch.isfinite(logits["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(logits["fp8"], logits["bf16"], dim=0)
    assert cosine > 0.98, float(cosine)
