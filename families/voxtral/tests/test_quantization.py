# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Voxtral language model: recipe, scales, rejected inputs, tiny engines."""

import copy
import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.voxtral import calibrate_scales, quantization
from families.voxtral.config import AudioConfig, TextConfig, VoxtralConfig, parse_config
from families.voxtral.quantization import (
    ACTIVATION_SCALES_FILENAME,
    PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    decoder_quantization,
    final_norm_head,
    quantize_fp8_weight,
    scale_key,
)

from .test_support import CONFIG as CHECKPOINT_CONFIG

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "voxtral-h3072-l30-i8192"
STEMS = tuple(stem for _, stem in PROJECTIONS)
CONFIG = parse_config(copy.deepcopy(CHECKPOINT_CONFIG))
OUTLIERS = [name for name, value in SCALES[KEY]["scales"].items() if value is None]


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(3072, np.float32)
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
    weight[1, 3] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_projection_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(CONFIG)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == {f"layer.{layer}.{stem}" for layer in range(30) for stem in STEMS}
    values = [value for value in entry.values() if value is not None]
    assert all(np.isfinite(value) and value > 0 for value in values)
    for stem in STEMS:
        kind = [
            value
            for name, value in entry.items()
            if name.endswith("." + stem) and value is not None
        ]
        assert max(kind) < 20 * statistics.median(kind)


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    scales = {f"layer.{layer}.{stem}": 1.0 for layer in range(4) for stem in STEMS}
    scales["layer.3.w_down"] = 21.0
    scales["layer.2.w_o"] = 19.0
    kept = calibrate_scales.drop_outliers(scales)
    assert kept["layer.3.w_down"] is None
    assert kept["layer.2.w_o"] == 19.0
    assert sum(value is None for value in kept.values()) == 1


def test_calibration_names_match_both_module_layouts_and_skip_other_modules():
    for name in (
        "language_model.model.layers.3.mlp.down_proj",
        "model.language_model.layers.3.mlp.down_proj",
    ):
        assert calibrate_scales.projection_name(name) == "layer.3.w_down"
    for name in (
        "audio_tower.layers.3.self_attn.q_proj",
        "audio_tower.layers.3.fc1",
        "multi_modal_projector.linear_1",
        "language_model.model.layers.3.mlp.down_proj.input_quantizer",
        "language_model.lm_head",
    ):
        assert calibrate_scales.projection_name(name) is None


def test_fp8_recipe_quantizes_every_projection_except_the_outliers():
    recipe = decoder_quantization(CONFIG, _norm(), "fp8")
    expected = {name: value for name, value in SCALES[KEY]["scales"].items() if value is not None}
    assert recipe.input_scales == expected
    assert len(expected) == 7 * 30 - len(OUTLIERS)


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    for broken, error in (
        (lambda entry: entry.pop("layer.3.w_up"), "no entry"),
        (lambda entry: entry.update({"layer.3.w_up": 0.0}), "positive"),
        (lambda entry: entry.update({"layer.3.w_up": float("nan")}), "positive"),
        (lambda entry: entry.update({"layer.3.w_up": True}), "positive"),
        (lambda entry: entry.update({"layer.3.w_up": "0.1"}), "positive"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda config, norm: entry)
        with pytest.raises(ValueError, match=error):
            decoder_quantization(CONFIG, _norm(), "fp8")


def test_other_configs_and_other_checkpoints_are_rejected():
    raw = copy.deepcopy(CHECKPOINT_CONFIG)
    raw["text_config"]["num_hidden_layers"] = 16
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(parse_config(raw), _norm(), "fp8")
    head = list(SCALES[KEY]["final_norm_head"])
    head[2] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(CONFIG, _norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(CONFIG, _norm(), unsupported)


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
    "quantization_name, precision", [("int8", "fp16"), ("nvfp4", "fp16"), ("fp8", "fp32")]
)
def test_build_rejects_unsupported_quantization(tmp_path, quantization_name, precision):
    from families.voxtral.model import build
    from tensorrt_model_connect import BuildRequest

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "x.bundle",
        family="voxtral",
        task="speech_transcription",
        precision=precision,
        quantization=quantization_name,
    )
    with pytest.raises(ValueError, match="quantization"):
        build(request, object())


class _TinyWeights:
    """The tensors ``build_decoder`` reads, random float32, with the real names."""

    def __init__(self, config):
        rng = np.random.default_rng(0)
        text = config.text
        kv = text.num_key_value_heads * text.head_dim
        prefix = "language_model.model"
        self.values = {
            f"{prefix}.norm.weight": np.ones(text.hidden_size, np.float32),
            "language_model.lm_head.weight": rng.standard_normal(
                (text.vocab_size, text.hidden_size)
            )
            / 8,
        }
        for layer in range(text.num_hidden_layers):
            name = f"{prefix}.layers.{layer}"
            for norm in ("input_layernorm", "post_attention_layernorm"):
                self.values[f"{name}.{norm}.weight"] = np.ones(text.hidden_size, np.float32)
            for key, rows, columns, bias in (
                ("self_attn.q_proj", text.hidden_size, text.hidden_size, False),
                ("self_attn.k_proj", kv, text.hidden_size, False),
                ("self_attn.v_proj", kv, text.hidden_size, False),
                ("self_attn.o_proj", text.hidden_size, text.hidden_size, False),
                ("mlp.gate_proj", text.intermediate_size, text.hidden_size, False),
                ("mlp.up_proj", text.intermediate_size, text.hidden_size, False),
                ("mlp.down_proj", text.hidden_size, text.intermediate_size, False),
            ):
                self.values[f"{name}.{key}.weight"] = rng.standard_normal(
                    (rows, columns)
                ) / np.sqrt(columns)
                if bias:
                    self.values[f"{name}.{key}.bias"] = rng.standard_normal(rows) / 8

    def linear(self, module, out_features, in_features):
        return self.matrix(f"{module}.weight", (out_features, in_features))

    def vector(self, name, size):
        return self.matrix(name, (size,))

    def matrix(self, name, shape):
        value = np.asarray(self.values[name], np.float32)
        assert value.shape == tuple(shape), name
        return value


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_decoder_has_fp8_weights_and_tracks_fp16(monkeypatch):
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.voxtral.graph import build_decoder

    text = TextConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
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
    config = VoxtralConfig(text=text, audio=audio, audio_token_id=127)
    scales = {f"layer.{layer}.{stem}": 0.02 for layer in range(2) for stem in STEMS}
    scales["layer.1.w_down"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda c, norm: scales)
    recipe = decoder_quantization(config, np.ones(128, np.float32), "fp8")
    assert len(recipe.input_scales) == 13
    capacity, rows = 16, 3
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    generator = torch.Generator(device="cuda").manual_seed(0)
    inputs = {
        "inputs_embeds": torch.randn(rows, 128, generator=generator, device="cuda").to(
            torch.float16
        ),
        "position_id": torch.arange(rows, dtype=torch.int32, device="cuda"),
        "attention_mask": torch.where(
            torch.arange(capacity, device="cuda")[None]
            <= torch.arange(rows, device="cuda")[:, None],
            0.0,
            float("-inf"),
        ),
    }
    for layer in range(2):
        for kind in ("k", "v"):
            inputs[f"cache_{kind}_{layer}"] = torch.zeros(
                capacity, 128, dtype=torch.float16, device="cuda"
            )
    logits = {}
    for name, quant in (("fp16", None), ("fp8", recipe)):
        plan = build_decoder(config, _TinyWeights(config), "fp16", capacity, 4, quant=quant)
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
                dtype = {trt.float32: torch.float32, trt.float16: torch.float16}[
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
    cosine = torch.nn.functional.cosine_similarity(logits["fp8"], logits["fp16"], dim=0)
    assert cosine > 0.98, float(cosine)
