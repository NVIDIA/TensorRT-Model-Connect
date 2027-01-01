# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Music Flamingo language decoder."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from families.musicflamingo import quantization
from families.musicflamingo.cli import BuildRequest, coerce_request
from families.musicflamingo.config import AudioConfig, MusicFlamingoConfig, TextConfig
from families.musicflamingo.quantization import (
    CALIBRATION_REQUESTS,
    FP8_E4M3_MAX,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    calibration_song,
    checked_scales,
    decoder_quantization,
    language_projections,
    projection_names,
    quantize_fp8_weight,
    scales_from_amax,
)


def _fp8_values(packed):
    import torch

    return torch.from_numpy(packed).view(torch.float8_e4m3fn).float().numpy()


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((32, 64)).astype(np.float32)
    weight[3, 5] = -7.5
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(7.5 / FP8_E4M3_MAX)
    restored = _fp8_values(packed) * scale
    # e4m3 keeps 3 mantissa bits: the relative error of a normal value is at most 2^-4.
    normal = np.abs(weight) > 2.0**-6 * scale
    assert np.all(np.abs(restored - weight)[normal] <= 2.0**-4 * np.abs(weight)[normal] + 1e-12)
    assert restored[3, 5] == pytest.approx(-7.5)


def test_fp8_weight_scale_has_a_floor_for_zero_and_tiny_weights():
    _, zero_scale = quantize_fp8_weight(np.zeros((4, 4), np.float32))
    _, tiny_scale = quantize_fp8_weight(np.full((4, 4), 1e-12, np.float32))
    assert zero_scale == tiny_scale == WEIGHT_SCALE_FLOOR


def test_fp8_weight_with_a_nonfinite_value_is_rejected():
    weight = np.ones((4, 4), np.float32)
    weight[1, 2] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_recipe_covers_the_seven_projections_of_every_layer():
    names = projection_names(28)
    assert len(names) == 28 * 7 == len(set(names))
    assert names[0] == "language_model.model.layers.0.self_attn.q_proj"
    assert names[-1] == "language_model.model.layers.27.mlp.down_proj"


def test_outlier_rule_keeps_only_scales_above_20x_the_median_of_their_kind_in_bf16():
    amax = {name: 4.48 for name in projection_names(4)}
    amax["language_model.model.layers.2.mlp.down_proj"] = 4.48 * 21
    amax["language_model.model.layers.1.mlp.up_proj"] = 4.48 * 19
    scales = scales_from_amax(amax)
    assert scales["language_model.model.layers.2.mlp.down_proj"] is None
    assert scales["language_model.model.layers.1.mlp.up_proj"] == pytest.approx(19 * 0.01)
    assert scales["language_model.model.layers.0.self_attn.q_proj"] == pytest.approx(0.01)
    assert sum(value is None for value in scales.values()) == 1


@pytest.mark.parametrize("value", [0.0, float("nan"), float("inf")])
def test_calibration_without_a_finite_positive_range_is_rejected(value):
    amax = {name: 1.0 for name in projection_names(1)}
    amax["language_model.model.layers.0.mlp.gate_proj"] = value
    with pytest.raises(ValueError, match="no finite input range"):
        scales_from_amax(amax)


def test_missing_or_invalid_scales_are_rejected():
    scales = dict.fromkeys(projection_names(2), 0.01)
    scales["language_model.model.layers.1.mlp.down_proj"] = None
    assert len(checked_scales(scales, 2)) == 13
    for bad in (0.0, -1.0, float("nan"), True, "0.1"):
        broken = {**scales, "language_model.model.layers.0.self_attn.k_proj": bad}
        with pytest.raises(ValueError, match="finite and positive"):
            checked_scales(broken, 2)
    del scales["language_model.model.layers.0.self_attn.o_proj"]
    with pytest.raises(ValueError, match="no scale"):
        checked_scales(scales, 2)


def test_calibration_module_names_match_both_layouts_and_skip_the_audio_tower():
    module = object()
    paths = [
        "model.language_model.layers.0.self_attn.q_proj",
        "language_model.model.layers.1.mlp.down_proj",
        "model.audio_tower.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.self_attn.q_proj.base",
        "model.language_model.layers.0.mlp.act_fn",
        "lm_head",
    ]
    model = SimpleNamespace(named_modules=lambda: [(path, module) for path in paths])
    assert sorted(language_projections(model)) == [
        "language_model.model.layers.0.self_attn.q_proj",
        "language_model.model.layers.1.mlp.down_proj",
    ]


def test_calibration_songs_are_deterministic_and_bounded():
    assert len(CALIBRATION_REQUESTS) == 8
    for index, request in enumerate(CALIBRATION_REQUESTS):
        first = calibration_song(request, seed=index)
        assert first.dtype == np.float32 and first.size == int(round(request["seconds"] * 16000))
        assert np.max(np.abs(first)) == pytest.approx(0.8)
        np.testing.assert_array_equal(first, calibration_song(request, seed=index))


def test_decoder_quantization_calibrates_every_projection(monkeypatch):
    seen = {}

    def amax(model_dir, names):
        seen["names"] = names
        return dict.fromkeys(names, 4.48)

    monkeypatch.setattr(quantization, "calibrate_input_amax", amax)
    recipe = decoder_quantization("checkpoint", 3, "fp8")
    assert seen["names"] == projection_names(3)
    assert recipe.input_scales == dict.fromkeys(projection_names(3), pytest.approx(0.01))
    with pytest.raises(ValueError, match="none or fp8"):
        decoder_quantization("checkpoint", 3, "nvfp4")


@pytest.mark.parametrize(
    ("routes", "route"), [("peep:match_dual_gemm=on", "-peep:match_dual_gemm=off"), ("", "unset")]
)
def test_fused_gate_up_kernel_is_turned_off_when_the_knob_is_listed(routes, route):
    import tensorrt as trt

    settings = SimpleNamespace(
        all_build_routes=routes, build_route="unset", profiling_verbosity=None
    )
    QuantContext({}).configure(settings)
    assert settings.build_route == route
    assert settings.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


def test_build_request_accepts_none_and_fp8_only(tmp_path):
    from tensorrt_model_connect import BuildRequest as SharedRequest

    assert BuildRequest(tmp_path).quantization == "none"
    assert BuildRequest(tmp_path, quantization="fp8").quantization == "fp8"
    for name in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            BuildRequest(tmp_path, quantization=name)
    shared = SharedRequest(
        tmp_path,
        tmp_path / "out",
        "musicflamingo",
        "audio_text_to_text",
        "bf16",
        quantization="fp8",
    )
    assert coerce_request(shared).quantization == "fp8"
    shared = SharedRequest(
        tmp_path, tmp_path / "out", "musicflamingo", "audio_text_to_text", "bf16"
    )
    assert coerce_request(shared).quantization == "none"


def test_cli_lists_the_quantization_choices():
    from pathlib import Path

    spec = json.loads((Path(quantization.__file__).parent / "cli.json").read_text(encoding="utf-8"))
    build = next(command for command in spec["commands"] if command["name"] == "build")
    argument = next(
        argument for argument in build["arguments"] if argument["name"] == "quantization"
    )
    assert argument["choices"] == ["none", "fp8"]


class _TinyWeights:
    """Deterministic random decoder weights by checkpoint name."""

    def __init__(self):
        self.rng = np.random.default_rng(1)

    def tensor(self, name, shape):
        if name.endswith("norm.weight"):
            return np.ones(shape, np.float32)
        return (0.05 * self.rng.standard_normal(shape)).astype(np.float32)

    def linear(self, module, out_features, in_features):
        return self.tensor(f"{module}.weight", (out_features, in_features))

    def vector(self, name, size):
        return self.tensor(name, (size,))

    def matrix(self, name, shape):
        return self.tensor(name, tuple(shape))


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_decoder_has_fp8_layers_and_tracks_bf16():
    import tensorrt as trt
    import torch

    from families.musicflamingo.graph import build_decoder

    text = TextConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=128,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=64,
    )
    audio = AudioConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        head_dim=16,
        num_mel_bins=8,
        max_source_positions=8,
    )
    config = MusicFlamingoConfig(
        text=text,
        audio=audio,
        audio_token_id=125,
        audio_bos_token_id=126,
        audio_eos_token_id=127,
        audio_rope_theta=1200.0,
    )
    scales = dict.fromkeys(projection_names(2), 0.02)
    scales["language_model.model.layers.1.mlp.down_proj"] = None
    recipe = QuantContext(checked_scales(scales, 2))
    assert len(recipe.input_scales) == 13
    capacity, rows = 16, 3
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    generator = torch.Generator(device="cuda").manual_seed(0)
    inputs = {
        "inputs_embeds": torch.randn(rows, 128, generator=generator, device="cuda").to(
            torch.bfloat16
        ),
        "position_id": torch.arange(rows, dtype=torch.int32, device="cuda"),
        "attention_mask": (
            torch.arange(capacity, device="cuda")[None]
            <= torch.arange(rows, device="cuda")[:, None]
        ).to(torch.int32),
    }
    for layer in range(2):
        for kind in ("k", "v"):
            inputs[f"cache_{kind}_{layer}"] = torch.zeros(
                capacity, 64, dtype=torch.bfloat16, device="cuda"
            )
    logits = {}
    for name, quant in (("bf16", None), ("fp8", recipe)):
        plan = build_decoder(config, _TinyWeights(), "bf16", capacity, 4, quant=quant)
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
                dtype = {trt.float32: torch.float32, trt.bfloat16: torch.bfloat16}[
                    engine.get_tensor_dtype(key)
                ]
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
        logits[name] = outputs["logits"].reshape(-1).float()
    assert torch.isfinite(logits["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(logits["fp8"], logits["bf16"], dim=0)
    assert cosine > 0.98, float(cosine)
