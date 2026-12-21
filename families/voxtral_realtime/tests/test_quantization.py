# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Voxtral Realtime language model: recipe, scales, rejected inputs, tiny engines."""

import io
import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.voxtral_realtime import calibrate_scales, quantization
from families.voxtral_realtime.quantization import (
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
KEY = "voxtral_realtime-h3072-l26-i9216"
LAYERS = 26
STEMS = tuple(stem for _, stem in PROJECTIONS)
CONFIG = {
    "text_config": {"hidden_size": 3072, "num_hidden_layers": LAYERS, "intermediate_size": 9216}
}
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
    assert set(entry) == {f"layer.{layer}.{stem}" for layer in range(LAYERS) for stem in STEMS}
    values = [value for value in entry.values() if value is not None]
    assert all(np.isfinite(value) and value > 0 for value in values)
    for stem in STEMS:
        kind = [
            value
            for name, value in entry.items()
            if name.endswith("." + stem) and value is not None
        ]
        # The 20x rule used the median over every layer, the dropped outliers included; over the kept values
        # the median is a little lower, so the largest kept down projection input (layer 25) sits at 23x.
        assert max(kind) < 25 * statistics.median(kind)


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    scales = {f"layer.{layer}.{stem}": 1.0 for layer in range(4) for stem in STEMS}
    scales["layer.3.w_down"] = 21.0
    scales["layer.2.w_o"] = 19.0
    kept = calibrate_scales.drop_outliers(scales)
    assert kept["layer.3.w_down"] is None
    assert kept["layer.2.w_o"] == 19.0
    assert sum(value is None for value in kept.values()) == 1


def test_calibration_names_match_the_decoder_projections_only():
    for name in (
        "model.language_model.layers.3.mlp.down_proj",
        "language_model.model.layers.3.mlp.down_proj",
    ):
        assert calibrate_scales.projection_name(name) == "layer.3.w_down"
    assert (
        calibrate_scales.projection_name("model.language_model.layers.25.self_attn.o_proj")
        == "layer.25.w_o"
    )
    for name in (
        "model.audio_tower.layers.3.self_attn.q_proj",
        "model.audio_tower.layers.3.mlp.down_proj",
        "model.multi_modal_projector.linear_1",
        "model.language_model.layers.3.ada_rms_norm.linear1",
        "model.language_model.layers.3.mlp.down_proj.input_quantizer",
        "lm_head",
    ):
        assert calibrate_scales.projection_name(name) is None


def test_calibration_reads_16_khz_mono_wav(tmp_path):
    import wave

    path = tmp_path / "clip.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(np.array([0, 16384, -32768], "<i2").tobytes())
    np.testing.assert_array_equal(calibrate_scales.read_wav(path), [0.0, 0.5, -1.0])
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(np.zeros(4, "<i2").tobytes())
    with pytest.raises(ValueError, match="mono"):
        calibrate_scales.read_wav(path)


def test_fp8_recipe_quantizes_every_projection_except_the_outliers():
    recipe = decoder_quantization(CONFIG, _norm(), "fp8")
    expected = {name: value for name, value in SCALES[KEY]["scales"].items() if value is not None}
    assert recipe.input_scales == expected
    assert len(expected) == 7 * LAYERS - len(OUTLIERS)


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
    other = {"text_config": {**CONFIG["text_config"], "num_hidden_layers": 16}}
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(other, _norm(), "fp8")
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


@pytest.mark.parametrize("quantization_name", ["int8", "nvfp4"])
def test_build_rejects_unsupported_quantization(tmp_path, quantization_name):
    from families.voxtral_realtime.model import build
    from tensorrt_model_connect import BuildRequest

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "x.bundle",
        family="voxtral_realtime",
        task="speech_transcription",
        precision="bf16",
        quantization=quantization_name,
    )
    with pytest.raises(ValueError, match="quantization"):
        build(request, object())


TINY = {
    "default_num_delay_tokens": 6,
    "text_config": {
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 128,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 1e6, "rope_type": "default"},
    },
}


class _TinyWeights:
    """The decoder tensors ``text_decoder`` reads, random BF16, with the real names."""

    def __init__(self):
        import ml_dtypes

        rng = np.random.default_rng(0)
        text = TINY["text_config"]
        width, inner, kv = text["hidden_size"], text["intermediate_size"], 2 * 32
        prefix = "language_model.model"
        shapes = {f"{prefix}.embed_tokens.weight": (128, width), f"{prefix}.norm.weight": None}
        for layer in range(2):
            name = f"{prefix}.layers.{layer}"
            shapes.update(
                {
                    f"{name}.input_layernorm.weight": None,
                    f"{name}.post_attention_layernorm.weight": None,
                    f"{name}.self_attn.q_proj.weight": (128, width),
                    f"{name}.self_attn.k_proj.weight": (kv, width),
                    f"{name}.self_attn.v_proj.weight": (kv, width),
                    f"{name}.self_attn.o_proj.weight": (width, 128),
                    f"{name}.ada_rms_norm.linear1.weight": (32, width),
                    f"{name}.ada_rms_norm.linear2.weight": (width, 32),
                    f"{name}.mlp.gate_proj.weight": (inner, width),
                    f"{name}.mlp.up_proj.weight": (inner, width),
                    f"{name}.mlp.down_proj.weight": (width, inner),
                }
            )
        self.values = {
            name: (
                np.ones(width) if shape is None else rng.standard_normal(shape) / np.sqrt(shape[1])
            ).astype(ml_dtypes.bfloat16)
            for name, shape in shapes.items()
        }

    def get_tensor(self, name):
        return self.values[name]


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_decoder_has_fp8_weights_and_tracks_bf16(monkeypatch):
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.voxtral_realtime.graph import text_decoder, write_plan

    scales = {f"layer.{layer}.{stem}": 0.02 for layer in range(2) for stem in STEMS}
    scales["layer.1.w_down"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda config, norm: scales)
    recipe = decoder_quantization(TINY, np.ones(128, np.float32), "fp8")
    assert len(recipe.input_scales) == 13
    capacity, position = 8, 3
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    generator = torch.Generator(device="cuda").manual_seed(0)
    inputs = {
        "audio_embed": torch.randn(1, 128, generator=generator, device="cuda").to(torch.bfloat16),
        "token_id": torch.tensor([5], dtype=torch.int32, device="cuda"),
        "position_id": torch.tensor([position], dtype=torch.int32, device="cuda"),
        "attention_mask": torch.where(
            torch.arange(capacity, device="cuda") <= position, 0.0, float("-inf")
        ).to(torch.bfloat16),
    }
    for layer in range(2):
        for kind in ("k", "v"):
            inputs[f"cache_{kind}_{layer}"] = torch.randn(
                capacity, 64, generator=generator, device="cuda"
            ).to(torch.bfloat16)
    logits = {}
    for name, quant in (("bf16", None), ("fp8", recipe)):
        output = io.BytesIO()
        write_plan(output, text_decoder, TINY, _TinyWeights(), capacity, False, quant)
        engine = runtime.deserialize_cuda_engine(output.getvalue())
        context = engine.create_execution_context()
        outputs = {}
        for index in range(engine.num_io_tensors):
            key = engine.get_tensor_name(index)
            if engine.get_tensor_mode(key) == trt.TensorIOMode.INPUT:
                context.set_tensor_address(key, inputs[key].data_ptr())
            else:
                dtype = {trt.float32: torch.float32, trt.bfloat16: torch.bfloat16}[
                    engine.get_tensor_dtype(key)
                ]
                outputs[key] = torch.empty(
                    tuple(engine.get_tensor_shape(key)), dtype=dtype, device="cuda"
                )
                context.set_tensor_address(key, outputs[key].data_ptr())
        stream = torch.cuda.current_stream()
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
