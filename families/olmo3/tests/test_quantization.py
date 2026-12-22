# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Olmo 3 decoder: recipe, scales, rejected inputs, tiny engines."""

import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.olmo3 import calibrate_scales, quantization
from families.olmo3.config import ModelConfig
from families.olmo3.quantization import (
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
KEY = "olmo3-h4096-l32-i11008"
STEMS = tuple(stem for _, stem in PROJECTIONS)


def _config(**overrides):
    data = {
        "model_type": "olmo3",
        "architectures": ["Olmo3ForCausalLM"],
        "attention_bias": False,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "vocab_size": 100278,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "num_hidden_layers": 32,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ]
        * 8,
        "sliding_window": 4096,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 65536,
        "rope_theta": 500000.0,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 8.0,
            "attention_factor": 1.2079441541679836,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 8192,
        },
        "eos_token_id": 100257,
        "pad_token_id": 100277,
    }
    data.update(overrides)
    if "num_hidden_layers" in overrides and "layer_types" not in overrides:
        data["layer_types"] = ["full_attention"] * overrides["num_hidden_layers"]
    return ModelConfig.from_dict(data)


OLMO3_7B = _config()


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(4096, np.float32)
    norm[:8] = SCALES[KEY]["final_norm_head"] if head is None else head
    return norm


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import ml_dtypes

    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(ml_dtypes.bfloat16)
    packed, scale = quantize_fp8_weight(weight)
    reference = weight.astype(np.float32)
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


def test_scale_file_covers_every_projection_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(OLMO3_7B)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == {f"layer.{layer}.{stem}" for layer in range(32) for stem in STEMS}
    assert all(value is not None and np.isfinite(value) and value > 0 for value in entry.values())
    for stem in STEMS:
        kind = [value for name, value in entry.items() if name.endswith("." + stem)]
        assert max(kind) < 20 * statistics.median(kind)


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    scales = {f"layer.{layer}.{stem}": 1.0 for layer in range(4) for stem in STEMS}
    scales["layer.3.w_down"] = 21.0
    scales["layer.2.w_q"] = 19.0
    kept = calibrate_scales.drop_outliers(scales)
    assert kept["layer.3.w_down"] is None
    assert kept["layer.2.w_q"] == 19.0
    assert sum(value is None for value in kept.values()) == 1


def test_calibration_names_and_samples():
    assert calibrate_scales.projection_name("model.layers.3.mlp.down_proj") == "layer.3.w_down"
    assert calibrate_scales.projection_name("model.layers.12.self_attn.k_proj") == "layer.12.w_k"
    for name in (
        "model.layers.3.self_attn.o_proj",
        "model.layers.3.mlp.down_proj.input_quantizer",
        "lm_head",
        "model.embed_tokens",
    ):
        assert calibrate_scales.projection_name(name) is None

    class Tokenizer:
        def apply_chat_template(self, turns, tokenize):
            assert tokenize is False
            return "|".join(f"{turn['role']}:{turn['content']}" for turn in turns)

    assert calibrate_scales.render(Tokenizer(), {"text": "plain"}) == "plain"
    sample = {"messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": "a"}]}
    assert calibrate_scales.render(Tokenizer(), sample) == "user:Continue.|assistant:a"


def test_fp8_recipe_quantizes_six_projections_of_every_layer():
    recipe = decoder_quantization(OLMO3_7B, _norm(), "fp8")
    assert recipe.input_scales == SCALES[KEY]["scales"]
    assert len(recipe.input_scales) == 6 * 32
    assert not any(name.endswith("w_o") for name in recipe.input_scales)


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    for broken, error in (
        (lambda entry: entry.pop("layer.3.w_up"), "no entry"),
        (lambda entry: entry.update({"layer.3.w_up": 0.0}), "positive"),
        (lambda entry: entry.update({"layer.3.w_up": float("inf")}), "positive"),
        (lambda entry: entry.update({"layer.3.w_up": True}), "positive"),
        (lambda entry: entry.update({"layer.3.w_up": "0.1"}), "positive"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm: entry)
        with pytest.raises(ValueError, match=error):
            decoder_quantization(OLMO3_7B, _norm(), "fp8")
    entry = dict(SCALES[KEY]["scales"], **{"layer.3.w_up": None})
    monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm: entry)
    assert "layer.3.w_up" not in decoder_quantization(OLMO3_7B, _norm(), "fp8").input_scales


def test_other_configs_and_other_checkpoints_are_rejected():
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(_config(num_hidden_layers=16), _norm(), "fp8")
    head = list(SCALES[KEY]["final_norm_head"])
    head[2] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(OLMO3_7B, _norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(OLMO3_7B, _norm(), unsupported)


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


@pytest.mark.parametrize(
    "change, error",
    [
        ({"quantization": "int8"}, "quantization"),
        ({"quantization": "nvfp4"}, "quantization"),
        ({"quantization": "fp8", "precision": "fp32"}, "bf16"),
    ],
)
def test_build_rejects_unsupported_quantization_requests(tmp_path, change, error):
    from families.olmo3.model import build
    from tensorrt_model_connect import BuildRequest

    request = BuildRequest(
        **{
            "model_dir": tmp_path,
            "output_path": tmp_path / "x.bundle",
            "family": "olmo3",
            "task": "text_continuation",
            "precision": "bf16",
            **change,
        }
    )
    with pytest.raises(ValueError, match=error):
        build(request, object())


def test_quantized_checkpoint_tensors_are_listed(tmp_path):
    from safetensors.numpy import save_file

    from families.olmo3.checkpoint import quantized_tensors

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "olmo3"}))
    save_file({"model.norm.weight": np.ones(4, np.float32)}, str(tmp_path / "model.safetensors"))
    assert quantized_tensors(tmp_path) == []
    save_file(
        {
            "model.layers.0.mlp.up_proj.weight": np.ones((2, 2), np.float32),
            "model.layers.0.mlp.up_proj.weight_scale": np.ones(1, np.float32),
        },
        str(tmp_path / "model.safetensors"),
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "olmo3", "quantization_config": {"quant_method": "fp8"}})
    )
    assert quantized_tensors(tmp_path) == [
        "config.json: quantization_config",
        "model.layers.0.mlp.up_proj.weight_scale",
    ]


def _tiny():
    import ml_dtypes

    from families.olmo3.checkpoint import expected_tensors

    cfg = _config(
        hidden_size=64,
        intermediate_size=128,
        vocab_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=8,
        max_position_embeddings=32,
        rope_scaling={
            "rope_type": "yarn",
            "factor": 8.0,
            "attention_factor": 1.2079441541679836,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 8,
        },
        eos_token_id=2,
        pad_token_id=0,
    )
    rng = np.random.default_rng(0)
    weights = {}
    for name, shape in expected_tensors(cfg).items():
        if len(shape) == 1:
            value = np.ones(shape, np.float32)
        else:
            value = rng.standard_normal(shape) / np.sqrt(shape[-1])
        weights[name] = value.astype(ml_dtypes.bfloat16)
    return cfg, weights


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engine_has_fp8_weights_and_tracks_bf16(monkeypatch):
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.olmo3.model import _build_plan

    cfg, weights = _tiny()
    scales = {f"layer.{layer}.{stem}": 0.02 for layer in range(2) for stem in STEMS}
    scales["layer.1.w_down"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda c, norm: scales)
    recipe = decoder_quantization(cfg, weights["model.norm.weight"], "fp8")
    assert len(recipe.input_scales) == 11
    cache, rows = 16, 3
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    mask = torch.full((rows, cache + rows), -1e4, device="cuda")
    mask[:, cache:] = torch.triu(torch.full((rows, rows), -1e4, device="cuda"), 1)
    inputs = {
        "token_id": torch.tensor([5, 17, 42], dtype=torch.int32, device="cuda"),
        "position_id": torch.arange(rows, dtype=torch.int32, device="cuda"),
        "attention_mask": mask,
    }
    for layer in range(2):
        for kind in ("k", "v"):
            inputs[f"cache_{kind}_{layer}"] = torch.zeros(
                cache, cfg.kv_width, dtype=torch.bfloat16, device="cuda"
            )
    logits = {}
    for name, quant in (("bf16", None), ("fp8", recipe)):
        plan, _ = _build_plan(cfg, weights, cache, False, quant)
        engine = runtime.deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        stream = torch.cuda.current_stream()
        context.set_optimization_profile_async(0, stream.cuda_stream)
        for key, tensor in inputs.items():
            context.set_input_shape(key, tuple(tensor.shape))
            context.set_tensor_address(key, tensor.data_ptr())
        outputs = {}
        for index in range(engine.num_io_tensors):
            key = engine.get_tensor_name(index)
            if engine.get_tensor_mode(key) == trt.TensorIOMode.OUTPUT:
                dtype = torch.float32 if key == "logits" else torch.bfloat16
                outputs[key] = torch.empty(
                    tuple(context.get_tensor_shape(key)), dtype=dtype, device="cuda"
                )
                context.set_tensor_address(key, outputs[key].data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
        torch.cuda.synchronize()
        info = (
            engine.create_engine_inspector()
            .get_engine_information(trt.LayerInformationFormat.JSON)
            .lower()
        )
        assert ("fp8" in info or "e4m3" in info) == (name == "fp8"), name
        logits[name] = outputs["logits"].reshape(-1)
    assert torch.isfinite(logits["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(logits["fp8"], logits["bf16"], dim=0)
    assert cosine > 0.98, float(cosine)
