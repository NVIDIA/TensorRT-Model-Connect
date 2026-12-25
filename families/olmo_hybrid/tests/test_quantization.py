# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Olmo Hybrid decoder: recipe, scales, tiny engines."""

import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.olmo_hybrid import calibrate_scales, quantization
from families.olmo_hybrid.config import ModelConfig
from families.olmo_hybrid.quantization import (
    ACTIVATION_SCALES_FILENAME,
    MLP_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    decoder_quantization,
    final_norm_head,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "olmo_hybrid-h3840-l32-i11008"
LAYER_TYPES = (["linear_attention"] * 3 + ["full_attention"]) * 8


def _config(**overrides):
    data = {
        "model_type": "olmo_hybrid",
        "architectures": ["OlmoHybridForCausalLM"],
        "hidden_size": 3840,
        "intermediate_size": 11008,
        "vocab_size": 100352,
        "num_hidden_layers": 32,
        "num_attention_heads": 30,
        "num_key_value_heads": 30,
        "hidden_act": "silu",
        "max_position_embeddings": 65536,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "layer_types": LAYER_TYPES,
        "linear_num_key_heads": 30,
        "linear_num_value_heads": 30,
        "linear_key_head_dim": 96,
        "linear_value_head_dim": 192,
        "linear_conv_kernel_dim": 4,
        "linear_allow_neg_eigval": True,
        "rms_norm_eps": 1e-6,
        "eos_token_id": 100257,
        "rope_parameters": {"rope_theta": None},
    }
    data.update(overrides)
    return ModelConfig.from_dict(data)


OLMO_HYBRID_7B = _config()


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(3840, np.float32)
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


def test_fp8_weight_scale_has_a_floor_and_rejects_nonfinite_weights():
    import ml_dtypes

    for weight in (np.zeros((4, 16), np.float32), np.full((4, 16), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR > 0
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        np.testing.assert_allclose(restored, weight, atol=WEIGHT_SCALE_FLOOR)
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_projection_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(OLMO_HYBRID_7B)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert sorted(entry) == sorted(projection_names(OLMO_HYBRID_7B))
    assert len(entry) == 24 * 8 + 8 * 7
    kept = {name: value for name, value in entry.items() if value is not None}
    assert all(np.isfinite(value) and value > 0 for value in kept.values())
    for stem in calibrate_scales.STEMS:
        kind = [value for name, value in kept.items() if name.endswith("." + stem)]
        assert max(kind) < 20 * statistics.median(kind)


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    scales = {f"layers.{layer}.{stem}": 1.0 for layer in range(4) for stem in MLP_PROJECTIONS}
    scales["layers.3.mlp.down_proj"] = 21.0
    scales["layers.2.mlp.up_proj"] = 19.0
    kept = calibrate_scales.drop_outliers(scales)
    assert kept["layers.3.mlp.down_proj"] is None
    assert kept["layers.2.mlp.up_proj"] == 19.0
    assert sum(value is None for value in kept.values()) == 1


def test_calibration_names_and_samples():
    name = calibrate_scales.projection_name
    assert name("model.layers.3.mlp.down_proj") == "layers.3.mlp.down_proj"
    assert name("model.layers.12.linear_attn.g_proj") == "layers.12.linear_attn.g_proj"
    assert name("model.layers.7.self_attn.o_proj") == "layers.7.self_attn.o_proj"
    for other in (
        "model.layers.3.linear_attn.a_proj",
        "model.layers.3.linear_attn.b_proj",
        "model.layers.3.mlp.down_proj.input_quantizer",
        "lm_head",
        "model.embed_tokens",
    ):
        assert name(other) is None
    assert calibrate_scales.render({"text": "plain"}) == "plain"
    sample = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    assert calibrate_scales.render(sample) == "q\n\na"


def test_fp8_recipe_quantizes_every_large_projection():
    recipe = decoder_quantization(OLMO_HYBRID_7B, _norm(), "fp8")
    kept = {name: value for name, value in SCALES[KEY]["scales"].items() if value is not None}
    assert recipe.input_scales == kept
    assert not any(name.endswith(("a_proj", "b_proj")) for name in recipe.input_scales)


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    name = "layers.3.mlp.up_proj"
    for broken, error in (
        (lambda entry: entry.pop(name), "no entry"),
        (lambda entry: entry.update({name: 0.0}), "positive"),
        (lambda entry: entry.update({name: float("inf")}), "positive"),
        (lambda entry: entry.update({name: True}), "positive"),
        (lambda entry: entry.update({name: "0.1"}), "positive"),
        (lambda entry: entry.update({"layers.3.linear_attn.a_proj": 0.1}), "unknown"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm: entry)
        with pytest.raises(ValueError, match=error):
            decoder_quantization(OLMO_HYBRID_7B, _norm(), "fp8")
    entry = dict(SCALES[KEY]["scales"], **{name: None})
    monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm: entry)
    assert name not in decoder_quantization(OLMO_HYBRID_7B, _norm(), "fp8").input_scales


def test_other_configs_and_other_checkpoints_are_rejected():
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(_config(intermediate_size=8192), _norm(), "fp8")
    head = list(SCALES[KEY]["final_norm_head"])
    head[2] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(OLMO_HYBRID_7B, _norm(head), "fp8")
    for other in ("int8", "nvfp4"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(OLMO_HYBRID_7B, _norm(), other)


@pytest.mark.parametrize(
    "routes, route",
    [
        ("peep:match_dual_gemm,peep:other", "-peep:match_dual_gemm=off"),
        ("peep:other", ""),
    ],
)
def test_fp8_builds_turn_the_fused_gate_up_kernel_off(routes, route):
    trt = pytest.importorskip("tensorrt")

    class Config:
        all_build_routes = routes
        build_route = ""
        profiling_verbosity = None

    config = Config()
    QuantContext({}).configure(config)
    assert config.build_route == route
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


@pytest.mark.parametrize("quantization_name", ["int8", "nvfp4"])
def test_build_rejects_unsupported_quantization(tmp_path, quantization_name):
    from families.olmo_hybrid.model import build
    from tensorrt_model_connect import BuildRequest

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "x.bundle",
        family="olmo_hybrid",
        task="text_continuation",
        precision="bf16",
        quantization=quantization_name,
    )
    with pytest.raises(ValueError, match="quantization"):
        build(request, object())


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_projection_tracks_bf16():
    """An FP8 ``Graph.linear`` builds real FP8 layers and stays close to BF16."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    import ml_dtypes

    from families.olmo_hybrid.graph import Graph

    rng = np.random.default_rng(3)
    rows, inner, outer = 5, 128, 96
    x = rng.standard_normal((rows, inner)).astype(np.float32)
    weight = (rng.standard_normal((outer, inner)) / np.sqrt(inner)).astype(ml_dtypes.bfloat16)
    name = "layers.0.mlp.up_proj"
    input_scale = float(np.abs(x).max()) / 448
    outputs = {}
    for label, quant in (("bf16", None), ("quantized", QuantContext({name: input_scale}))):
        logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        config = builder.create_builder_config()
        config.clear_flag(trt.BuilderFlag.TF32)
        if quant is not None:
            quant.configure(config)
        graph = Graph(network, quant)
        source = network.add_input("x", trt.bfloat16, (rows, inner))
        graph.output("y", graph.cast(graph.linear(source, weight, name), trt.float32))
        plan = builder.build_serialized_network(network, config)
        assert plan is not None
        engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
        if quant is not None:
            info = engine.create_engine_inspector().get_engine_information(
                trt.LayerInformationFormat.JSON
            )
            assert "FP8" in info or "e4m3" in info, info[:2000]
        context = engine.create_execution_context()
        source_t = torch.from_numpy(x).to(torch.bfloat16).cuda()
        result = torch.empty((rows, outer), dtype=torch.float32, device="cuda")
        context.set_tensor_address("x", source_t.data_ptr())
        context.set_tensor_address("y", result.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs[label] = result.reshape(-1)
    assert torch.isfinite(outputs["quantized"]).all()
    cosine = torch.nn.functional.cosine_similarity(outputs["quantized"], outputs["bf16"], dim=0)
    assert cosine > 0.99, float(cosine)
