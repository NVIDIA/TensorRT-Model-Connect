# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Granite 4.0 Hybrid decoder: recipe, scales, rejected inputs."""

import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.granitemoehybrid import calibrate_scales, quantization
from families.granitemoehybrid.config import parse_config
from families.granitemoehybrid.quantization import (
    ACTIVATION_SCALES_FILENAME,
    ATTENTION_PROJECTIONS,
    MAMBA_PROJECTIONS,
    MLP_PROJECTIONS,
    RECIPE,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    decoder_quantization,
    final_norm_head,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "granitemoehybrid-h768-l32-i2048"
# Layer order of the published Granite 4.0 H 350M checkpoint.
ATTENTION_LAYERS = (10, 13, 17, 27)


def _config(layers=32):
    types = ["attention" if index in ATTENTION_LAYERS else "mamba" for index in range(layers)]
    return parse_config(
        {
            "model_type": "granitemoehybrid",
            "architectures": ["GraniteMoeHybridForCausalLM"],
            "num_local_experts": 0,
            "num_experts_per_tok": 0,
            "tie_word_embeddings": True,
            "position_embedding_type": "nope",
            "hidden_size": 768,
            "shared_intermediate_size": 2048,
            "num_attention_heads": 12,
            "num_key_value_heads": 4,
            "mamba_n_heads": 48,
            "mamba_d_head": 32,
            "mamba_d_state": 128,
            "vocab_size": 100352,
            "num_hidden_layers": layers,
            "layer_types": types,
        }
    )


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(768, np.float32)
    norm[:8] = SCALES[KEY]["final_norm_head"] if head is None else head
    return norm


def _restore(packed, scale):
    import torch

    return torch.from_numpy(packed).view(torch.float8_e4m3fn).float().numpy() * scale


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(_restore(packed, scale), weight, rtol=2**-4, atol=scale * 2**-9)


def test_fp8_weight_scale_has_a_floor_for_zero_and_tiny_weights():
    for weight in (np.zeros((4, 16), np.float32), np.full((4, 16), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR > 0
        restored = _restore(packed, scale)
        assert np.isfinite(restored).all()
        np.testing.assert_allclose(restored, weight, atol=WEIGHT_SCALE_FLOOR)


def test_fp8_weight_with_a_nonfinite_value_is_rejected():
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_projection_of_the_published_model():
    cfg = _config()
    assert scale_key(cfg) == KEY and list(SCALES) == [KEY]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(np.isfinite(head))
    entry = SCALES[KEY]["scales"]
    assert set(entry) == set(projection_names(cfg)) and len(entry) == 28 * 4 + 4 * 6
    for stem in MAMBA_PROJECTIONS + ATTENTION_PROJECTIONS + MLP_PROJECTIONS:
        kind = [
            value
            for name, value in entry.items()
            if name.endswith("." + stem) and value is not None
        ]
        assert kind and all(np.isfinite(value) and value > 0 for value in kind)
        assert max(kind) < 10 * statistics.median(kind)


def test_outlier_rule_drops_only_scales_above_10x_the_median_of_their_kind():
    stems = MAMBA_PROJECTIONS + MLP_PROJECTIONS
    scales = {f"layers.{layer}.{stem}": 1.0 for layer in range(4) for stem in stems}
    scales["layers.3.shared_mlp.output_linear"] = 11.0
    scales["layers.2.mamba.in_proj"] = 9.0
    kept = calibrate_scales.mark_outliers(scales)
    assert kept["layers.3.shared_mlp.output_linear"] is None
    assert kept["layers.2.mamba.in_proj"] == 9.0
    assert sum(value is None for value in kept.values()) == 1


def test_calibration_names_windows_and_cli():
    name = calibrate_scales.scale_name
    assert name("model.layers.3.mamba.in_proj") == "layers.3.mamba.in_proj"
    assert name("model.layers.10.self_attn.o_proj") == "layers.10.self_attn.o_proj"
    assert name("model.layers.0.shared_mlp.output_linear") == "layers.0.shared_mlp.output_linear"
    for other in (
        "model.layers.3.mamba.in_proj.input_quantizer",
        "model.layers.3.mamba",
        "model.layers.3.mamba.conv1d",
        "model.embed_tokens",
        "lm_head",
    ):
        assert name(other) is None
    assert calibrate_scales.windows([list(range(10))], 4, 8) == [[0, 1, 2, 3]]
    assert calibrate_scales.windows([list(range(30)), [7]], 4, 3) == [
        [0, 1, 2, 3],
        [8, 9, 10, 11],
        [16, 17, 18, 19],
    ]
    assert calibrate_scales.sample_text({"text": "a"}) == "a"
    messages = {
        "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    }
    assert calibrate_scales.sample_text(messages) == "a\nb"
    with pytest.raises(SystemExit):
        calibrate_scales.main(["--help"])


def test_fp8_recipe_quantizes_mamba_and_mlp_projections_except_outliers():
    cfg = _config()
    recipe = decoder_quantization(cfg, _norm(), "fp8")
    entry = SCALES[KEY]["scales"]
    expected = {
        name: value
        for name, value in entry.items()
        if value is not None and name.split(".", 2)[2] in RECIPE
    }
    assert recipe.input_scales == expected
    assert not any(name.split(".", 2)[2] in ATTENTION_PROJECTIONS for name in recipe.input_scales)
    assert len(projection_names(cfg, RECIPE)) == 28 * 2 + 32 * 2
    for other in ("lm_head", "layers.10.self_attn.q_proj", "layers.0.mamba.conv1d"):
        assert not recipe.quantized(other)


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    cfg = _config()
    target = "layers.3.mamba.in_proj"
    for broken, error in (
        (lambda entry: entry.pop(target), "no entry"),
        (lambda entry: entry.update({target: 0.0}), "positive"),
        (lambda entry: entry.update({target: -1.0}), "positive"),
        (lambda entry: entry.update({target: float("nan")}), "positive"),
        (lambda entry: entry.update({target: float("inf")}), "positive"),
        (lambda entry: entry.update({target: True}), "positive"),
        (lambda entry: entry.update({target: "0.1"}), "positive"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm: entry)
        with pytest.raises(ValueError, match=error):
            decoder_quantization(cfg, _norm(), "fp8")
    entry = dict(SCALES[KEY]["scales"], **{target: None})
    monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm: entry)
    assert target not in decoder_quantization(cfg, _norm(), "fp8").input_scales


def test_other_configs_checkpoints_and_quantizations_are_rejected():
    head = list(SCALES[KEY]["final_norm_head"])
    head[2] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(_config(), _norm(head), "fp8")
    with pytest.raises(NotImplementedError, match="granitemoehybrid-h768-l30-i2048"):
        decoder_quantization(_config(30), _norm(), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(_config(), _norm(), unsupported)


@pytest.mark.parametrize(
    "routes, route",
    [("peep:match_dual_gemm,peep:other", "-peep:match_dual_gemm=off"), ("peep:other", "")],
)
def test_fused_gate_up_kernel_is_turned_off_when_the_knob_is_listed(routes, route):
    trt = pytest.importorskip("tensorrt")

    class Settings:
        all_build_routes = routes
        build_route = ""
        profiling_verbosity = None

    settings = Settings()
    QuantContext({}).configure(settings)
    assert settings.build_route == route
    assert settings.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


@pytest.mark.parametrize(
    "precision, quantization_name, message",
    [
        ("bf16", "int8", "quantization must be none or fp8"),
        ("bf16", "nvfp4", "quantization must be none or fp8"),
        ("fp32", "fp8", "requires precision bf16"),
    ],
)
def test_build_rejects_unsupported_quantization(tmp_path, precision, quantization_name, message):
    from families.granitemoehybrid.model import build
    from tensorrt_model_connect import BuildRequest

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "x.bundle",
        family="granitemoehybrid",
        task="text_continuation",
        precision=precision,
        quantization=quantization_name,
    )
    with pytest.raises(ValueError, match=message):
        build(request, object())


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("fp32", [False, True])
def test_tiny_fp8_projection_has_fp8_weights_and_tracks_the_bf16_projection(fp32):
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.granitemoehybrid.checkpoint import BF16
    from families.granitemoehybrid.graph import _Graph

    name = "layers.0.shared_mlp.input_linear"
    rng = np.random.default_rng(0)
    weight = (rng.standard_normal((128, 64)) / 8).astype(BF16)
    row = rng.standard_normal((1, 64)).astype(np.float32)
    recipe = QuantContext({name: float(np.abs(row).max()) / 448})
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    outputs = {}
    for label, quant in (("bf16", None), ("fp8", recipe)):
        builder = trt.Builder(logger)
        net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        settings = builder.create_builder_config()
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if quant is not None:
            quant.configure(settings)
        graph = _Graph(net, trt.bfloat16, quant)
        value = net.add_input("value", trt.bfloat16, (1, 64))
        result = graph.cast(graph.linear(value, weight, fp32=fp32, name=name), trt.float32)
        result.name = "projection"
        net.mark_output(result)
        plan = builder.build_serialized_network(net, settings)
        assert plan is not None
        engine = runtime.deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        tensors = {
            "value": torch.tensor(row, device="cuda").to(torch.bfloat16),
            "projection": torch.empty((1, 128), device="cuda"),
        }
        for key, tensor in tensors.items():
            assert context.set_tensor_address(key, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        info = (
            engine.create_engine_inspector()
            .get_engine_information(trt.LayerInformationFormat.JSON)
            .lower()
        )
        assert ("fp8" in info or "e4m3" in info) == (label == "fp8"), label
        outputs[label] = tensors["projection"].reshape(-1)
    assert torch.isfinite(outputs["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(outputs["fp8"], outputs["bf16"], dim=0)
    assert cosine > 0.99, float(cosine)
