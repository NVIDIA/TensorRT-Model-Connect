# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the MiniCPM-OCR text decoder: recipe, scales, rejected inputs, a tiny engine."""

from __future__ import annotations

import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.minicpm_ocr import calibrate_fp8_scales, quantization
from families.minicpm_ocr.checkpoint import ModelConfig, TextConfig, VisionConfig
from families.minicpm_ocr.model import build
from families.minicpm_ocr.quantization import (
    ACTIVATION_SCALES_FILENAME,
    WEIGHT_SCALE_FLOOR,
    decoder_quantization,
    final_norm_head,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)
from tensorrt_model_connect import BuildRequest

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "minicpm_ocr-h1024-l24-i3584"
LAYER_TYPES = tuple(
    "full_attention" if layer % 4 == 3 else "linear_attention" for layer in range(24)
)


def _text(**changes) -> TextConfig:
    values = dict(
        hidden_size=1024,
        intermediate_size=3584,
        num_layers=24,
        layer_types=LAYER_TYPES,
        num_heads=8,
        num_kv_heads=2,
        head_dim=256,
        rotary_dim=64,
        rope_theta=1e7,
        rms_norm_eps=1e-6,
        linear_conv_kernel=4,
        linear_key_heads=16,
        linear_value_heads=16,
        linear_key_dim=128,
        linear_value_dim=128,
        vocab_size=248100,
        max_position_embeddings=262144,
    )
    values.update(changes)
    return TextConfig(**values)


RELEASE = _text()


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.zeros(1024, np.float32)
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
    assert np.abs(restored).max() == pytest.approx(np.abs(weight).max())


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


def test_recipe_lists_the_projections_of_each_layer_kind():
    names = projection_names(("linear_attention", "full_attention"))
    prefix = "model.language_model.layers"
    assert names == [
        f"{prefix}.0.linear_attn.in_proj_qkv",
        f"{prefix}.0.linear_attn.in_proj_z",
        f"{prefix}.0.linear_attn.out_proj",
        f"{prefix}.0.mlp.gate_proj",
        f"{prefix}.0.mlp.up_proj",
        f"{prefix}.0.mlp.down_proj",
        f"{prefix}.1.self_attn.q_proj",
        f"{prefix}.1.self_attn.k_proj",
        f"{prefix}.1.self_attn.v_proj",
        f"{prefix}.1.self_attn.o_proj",
        f"{prefix}.1.mlp.gate_proj",
        f"{prefix}.1.mlp.up_proj",
        f"{prefix}.1.mlp.down_proj",
    ]
    # The 16-output DeltaNet gate inputs stay unquantized.
    assert not any(name.endswith(("in_proj_a", "in_proj_b")) for name in names)


def test_scale_file_covers_every_projection_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(RELEASE)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == set(projection_names(LAYER_TYPES))
    assert len(entry) == 18 * 6 + 6 * 7
    values = [value for value in entry.values() if value is not None]
    assert all(np.isfinite(value) and value > 0 for value in values)


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    names = projection_names(("linear_attention",) * 4)
    scales = {name: 1.0 for name in names}
    scales["model.language_model.layers.3.mlp.down_proj"] = 21.0
    scales["model.language_model.layers.2.linear_attn.out_proj"] = 19.0
    kept = calibrate_fp8_scales.drop_outliers(scales)
    assert kept["model.language_model.layers.3.mlp.down_proj"] is None
    assert kept["model.language_model.layers.2.linear_attn.out_proj"] == 19.0
    assert sum(value is None for value in kept.values()) == 1


def test_calibration_names_match_recipe_modules_only():
    for name in (
        "model.language_model.layers.3.mlp.down_proj",
        "model.language_model.layers.7.self_attn.o_proj",
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
    ):
        assert calibrate_fp8_scales.projection_name(name) == name
    for name in (
        "model.vision_tower.encoder.layers.3.mlp.fc1",
        "model.vision_tower.encoder.layers.3.self_attn.q_proj",
        "model.merger.mlp.0.linear_1",
        "model.language_model.layers.0.linear_attn.in_proj_a",
        "model.language_model.layers.0.linear_attn.in_proj_b",
        "model.language_model.layers.3.mlp.down_proj.input_quantizer",
        "lm_head",
    ):
        assert calibrate_fp8_scales.projection_name(name) is None


def test_calibration_images_are_taken_in_name_order(tmp_path):
    for name in ("b.png", "a.jpg", "c.txt", "d.jpeg"):
        (tmp_path / name).write_bytes(b"")
    assert [path.name for path in calibrate_fp8_scales.calibration_images(tmp_path, 2)] == [
        "a.jpg",
        "b.png",
    ]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no calibration images"):
        calibrate_fp8_scales.calibration_images(empty, 1)


def test_fp8_recipe_quantizes_every_projection_with_a_scale():
    recipe = decoder_quantization(RELEASE, _norm(), "fp8")
    expected = {name: value for name, value in SCALES[KEY]["scales"].items() if value is not None}
    assert recipe.input_scales == expected
    for stem in (
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ):
        kind = [value for name, value in recipe.input_scales.items() if name.endswith("." + stem)]
        assert kind and max(kind) < 20 * statistics.median(kind), stem
    assert recipe.quantized("model.language_model.layers.0.mlp.up_proj")
    assert not recipe.quantized("model.language_model.layers.0.linear_attn.in_proj_a")
    assert not recipe.quantized(None)


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    name = "model.language_model.layers.3.mlp.up_proj"
    for broken, error in (
        (lambda entry: entry.pop(name), "no entry"),
        (lambda entry: entry.update({name: 0.0}), "positive"),
        (lambda entry: entry.update({name: float("nan")}), "positive"),
        (lambda entry: entry.update({name: True}), "positive"),
        (lambda entry: entry.update({name: "0.1"}), "positive"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(
            quantization, "load_activation_scales", lambda text, norm, path=None: entry
        )
        with pytest.raises(ValueError, match=error):
            decoder_quantization(RELEASE, _norm(), "fp8")


def test_other_configs_and_other_checkpoints_are_rejected():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        decoder_quantization(_text(hidden_size=2048, intermediate_size=6144), _norm(), "fp8")
    # Same decoder config, other weights (for example a fine-tune).
    head = list(SCALES[KEY]["final_norm_head"])
    head[3] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        decoder_quantization(RELEASE, _norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(RELEASE, _norm(), unsupported)


@pytest.mark.parametrize(
    "change, error",
    [
        ({"quantization": "int8"}, "quantization"),
        ({"quantization": "nvfp4"}, "quantization"),
        ({"quantization": "fp8", "precision": "fp32"}, "fp16 precision only"),
    ],
)
def test_build_rejects_unsupported_quantization_requests(tmp_path, change, error):
    request = BuildRequest(
        **{
            "model_dir": tmp_path,
            "output_path": tmp_path / "x.bundle",
            "family": "minicpm_ocr",
            "task": "images_text_to_text",
            "precision": "fp16",
            **change,
        }
    )
    with pytest.raises(ValueError, match=error):
        build(request, object())


def _tiny_weights(text: TextConfig) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(2026)

    def matrix(rows, columns):
        return (rng.standard_normal((rows, columns)) / np.sqrt(columns)).astype(np.float32)

    hidden, inter = text.hidden_size, text.intermediate_size
    lin = text.linear_value_heads * text.linear_value_dim
    conv_dim = 3 * lin
    kv = text.num_kv_heads * text.head_dim
    weights = {
        "model.language_model.embed_tokens.weight": matrix(text.vocab_size, hidden),
        "model.language_model.norm.weight": np.zeros(hidden, np.float32),
    }
    for layer, kind in enumerate(text.layer_types):
        p = f"model.language_model.layers.{layer}"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            weights[f"{p}.{norm}.weight"] = np.zeros(hidden, np.float32)
        weights[f"{p}.mlp.gate_proj.weight"] = matrix(inter, hidden)
        weights[f"{p}.mlp.up_proj.weight"] = matrix(inter, hidden)
        weights[f"{p}.mlp.down_proj.weight"] = matrix(hidden, inter)
        if kind == "linear_attention":
            lp = f"{p}.linear_attn"
            weights[f"{lp}.in_proj_qkv.weight"] = matrix(conv_dim, hidden)
            weights[f"{lp}.in_proj_z.weight"] = matrix(lin, hidden)
            weights[f"{lp}.in_proj_b.weight"] = matrix(text.linear_value_heads, hidden)
            weights[f"{lp}.in_proj_a.weight"] = matrix(text.linear_value_heads, hidden)
            weights[f"{lp}.conv1d.weight"] = (rng.standard_normal((conv_dim, 1, 4)) * 0.3).astype(
                np.float32
            )
            weights[f"{lp}.A_log"] = rng.uniform(-1.0, 0.0, size=(text.linear_value_heads,)).astype(
                np.float32
            )
            weights[f"{lp}.dt_bias"] = rng.uniform(
                -0.2, 0.2, size=(text.linear_value_heads,)
            ).astype(np.float32)
            weights[f"{lp}.norm.weight"] = np.ones(text.linear_value_dim, np.float32)
            weights[f"{lp}.out_proj.weight"] = matrix(hidden, lin)
        else:
            ap = f"{p}.self_attn"
            weights[f"{ap}.q_proj.weight"] = matrix(2 * text.num_heads * text.head_dim, hidden)
            weights[f"{ap}.k_proj.weight"] = matrix(kv, hidden)
            weights[f"{ap}.v_proj.weight"] = matrix(kv, hidden)
            weights[f"{ap}.q_norm.weight"] = np.zeros(text.head_dim, np.float32)
            weights[f"{ap}.k_norm.weight"] = np.zeros(text.head_dim, np.float32)
            weights[f"{ap}.o_proj.weight"] = matrix(hidden, text.num_heads * text.head_dim)
    return weights


@pytest.mark.gpu
def test_tiny_fp8_decoder_has_fp8_weights_and_tracks_fp16(monkeypatch):
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT build requires CUDA")
    from families.minicpm_ocr.decoder import build_decoder_engine

    text = _text(
        hidden_size=128,
        intermediate_size=256,
        num_layers=2,
        layer_types=("linear_attention", "full_attention"),
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        rotary_dim=16,
        linear_key_heads=4,
        linear_value_heads=4,
        linear_key_dim=32,
        linear_value_dim=32,
        vocab_size=128,
        max_position_embeddings=128,
    )
    config = ModelConfig(text, VisionConfig(64, 128, 1, 4, 14, 224, 1e-6), 1, (2, 2), (2,), {})
    weights = _tiny_weights(text)
    names = projection_names(text.layer_types)
    scales = {name: 4.0 / 448 for name in names}
    scales[names[-1]] = None  # the last down_proj stays FP16
    monkeypatch.setattr(
        quantization, "load_activation_scales", lambda text, norm, path=None: scales
    )
    recipe = decoder_quantization(text, weights["model.language_model.norm.weight"], "fp8")
    assert len(recipe.input_scales) == len(names) - 1

    class _Checkpoint:
        def has(self, name):
            return name in weights

        def tensor(self, name, shape=None):
            assert shape is None or weights[name].shape == tuple(shape), name
            return weights[name]

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    dtypes = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32}
    logits = {}
    for label, quant in (("fp16", None), ("fp8", recipe)):
        # The one-token step engine: it needs no native GDN kernel.
        plan = build_decoder_engine(
            _Checkpoint(), config, "fp16", 16, False, max_chunk=None, quant=quant
        )
        engine = runtime.deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        buffers = {}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            shape = tuple(engine.get_tensor_shape(name))
            buffers[name] = torch.zeros(
                shape, dtype=dtypes[engine.get_tensor_dtype(name)], device="cuda"
            )
            context.set_tensor_address(name, buffers[name].data_ptr())
        buffers["token_id"].fill_(5)
        buffers["attention_mask"][:, :-1] = -1.0e4  # only the new row is visible
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        info = (
            engine.create_engine_inspector()
            .get_engine_information(trt.LayerInformationFormat.JSON)
            .lower()
        )
        assert ("fp8" in info or "e4m3" in info) == (label == "fp8"), label
        step1_logits = buffers["logits"].reshape(-1).float().clone()
        for state_name in ("present_conv_0", "present_ssm_0", "present_k_0", "present_v_0"):
            assert torch.isfinite(buffers[state_name]).all(), (label, state_name)

        # Feed step-1 recurrent and KV outputs into a second decode step to verify
        # finite state propagation across consecutive tokens.
        buffers["conv_state_0"].copy_(buffers["present_conv_0"])
        buffers["ssm_state_0"].copy_(buffers["present_ssm_0"])
        buffers["cache_k_0"][0].copy_(buffers["present_k_0"][0])
        buffers["cache_v_0"][0].copy_(buffers["present_v_0"][0])
        buffers["token_id"].fill_(11)
        buffers["position_id"].fill_(1)
        buffers["attention_mask"].fill_(-1.0e4)
        buffers["attention_mask"][:, 0] = 0.0
        buffers["attention_mask"][:, -1] = 0.0
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        step2_logits = buffers["logits"].reshape(-1).float().clone()
        for state_name in ("present_conv_0", "present_ssm_0", "present_k_0", "present_v_0"):
            assert torch.isfinite(buffers[state_name]).all(), (label, "step2", state_name)
        logits[label] = (step1_logits, step2_logits)
    for step_idx, min_cosine in ((0, 0.98), (1, 0.95)):
        assert torch.isfinite(logits["fp8"][step_idx]).all(), step_idx
        cosine = torch.nn.functional.cosine_similarity(
            logits["fp8"][step_idx], logits["fp16"][step_idx], dim=0
        )
        assert cosine > min_cosine, (step_idx, float(cosine))
