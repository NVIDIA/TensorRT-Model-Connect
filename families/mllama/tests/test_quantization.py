# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Mllama language model: recipe, scales, rejected inputs, tiny engines."""

import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.mllama import calibrate_scales, quantization
from families.mllama.config import ModelConfig
from families.mllama.model import build
from families.mllama.quantization import (
    ACTIVATION_SCALES_FILENAME,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    decoder_quantization,
    final_norm_head,
    quantize_fp8_weight,
    scale_key,
    scale_names,
)
from families.mllama.tests.test_model import LLAMA_3_2_11B_VISION
from tensorrt_model_connect import BuildRequest

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "mllama-h4096-l40-i14336-x8"
TEXT = ModelConfig.from_dict(LLAMA_3_2_11B_VISION).text
CROSS = TEXT.cross_attention_layers


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(4096, np.float32)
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
    weight[1, 3] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_recipe_names_follow_the_layer_kind():
    names = scale_names(TEXT)
    assert len(names) == 32 * 7 + 8 * 5
    for layer in CROSS:
        stems = {name.split(".")[2] for name in names if name.startswith(f"layer.{layer}.")}
        # The image key and value projections run in the vision engine and stay BF16.
        assert stems == {"w_q", "w_o", "w_gate", "w_up", "w_down"}
    assert {name.split(".")[2] for name in names if name.startswith("layer.0.")} == {
        "w_q",
        "w_k",
        "w_v",
        "w_o",
        "w_gate",
        "w_up",
        "w_down",
    }


def test_scale_file_covers_every_projection_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(TEXT)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert sorted(entry) == sorted(scale_names(TEXT))
    values = [value for value in entry.values() if value is not None]
    assert all(np.isfinite(value) and value > 0 for value in values)


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_group():
    scales = {name: 1.0 for name in scale_names(TEXT)}
    scales["layer.4.w_down"] = 21.0
    scales["layer.5.w_o"] = 19.0
    # Cross-attention stems are their own group: a large cross-attention q scale is kept
    # while it is within 20x of the other cross-attention q scales.
    for layer in CROSS:
        scales[f"layer.{layer}.w_q"] = 30.0
    kept = calibrate_scales.drop_outliers(scales, CROSS)
    assert kept["layer.4.w_down"] is None
    assert kept["layer.5.w_o"] == 19.0
    assert all(kept[f"layer.{layer}.w_q"] == 30.0 for layer in CROSS)
    assert sum(value is None for value in kept.values()) == 1
    assert calibrate_scales.scale_group("layer.3.w_q", CROSS) == "cross.w_q"
    assert calibrate_scales.scale_group("layer.4.w_q", CROSS) == "self.w_q"
    assert calibrate_scales.scale_group("layer.3.w_up", CROSS) == "w_up"


def test_calibration_names_match_both_module_layouts_and_skip_other_modules():
    for name in (
        "language_model.model.layers.4.mlp.down_proj",
        "model.language_model.layers.4.mlp.down_proj",
    ):
        assert calibrate_scales.projection_name(name, CROSS) == "layer.4.w_down"
    assert (
        calibrate_scales.projection_name("model.language_model.layers.3.cross_attn.o_proj", CROSS)
        == "layer.3.w_o"
    )
    assert (
        calibrate_scales.projection_name("model.language_model.layers.12.self_attn.k_proj", CROSS)
        == "layer.12.w_k"
    )
    for name in (
        "model.language_model.layers.3.cross_attn.k_proj",
        "model.language_model.layers.3.cross_attn.v_proj",
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.4.cross_attn.q_proj",
        "model.vision_model.transformer.layers.3.self_attn.q_proj",
        "model.vision_model.global_transformer.layers.3.mlp.fc1",
        "model.multi_modal_projector",
        "model.language_model.layers.4.mlp.down_proj.input_quantizer",
        "lm_head",
    ):
        assert calibrate_scales.projection_name(name, CROSS) is None


def test_fp8_recipe_quantizes_every_listed_projection_except_outliers():
    recipe = decoder_quantization(TEXT, _norm(), "fp8")
    expected = {name: value for name, value in SCALES[KEY]["scales"].items() if value is not None}
    assert recipe.input_scales == expected
    outliers = [name for name, value in SCALES[KEY]["scales"].items() if value is None]
    assert len(expected) == 32 * 7 + 8 * 5 - len(outliers)
    for group in {calibrate_scales.scale_group(name, CROSS) for name in expected}:
        kind = [
            value
            for name, value in recipe.input_scales.items()
            if calibrate_scales.scale_group(name, CROSS) == group
        ]
        assert max(kind) < 20 * statistics.median(kind)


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
        monkeypatch.setattr(quantization, "load_activation_scales", lambda text, norm: entry)
        with pytest.raises(ValueError, match=error):
            decoder_quantization(TEXT, _norm(), "fp8")


def test_other_configs_and_other_checkpoints_are_rejected():
    raw = json.loads(json.dumps(LLAMA_3_2_11B_VISION))
    raw["text_config"]["num_hidden_layers"] = 100
    raw["text_config"]["cross_attention_layers"] = [3, 8, 13, 18, 23, 28, 33, 38, 43, 48]
    other = ModelConfig.from_dict(raw).text
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(other, _norm(), "fp8")
    # Same text config, other weights (for example a fine-tune).
    head = list(SCALES[KEY]["final_norm_head"])
    head[3] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(TEXT, _norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(TEXT, _norm(), unsupported)


@pytest.mark.parametrize(
    "routes, route",
    [("peep:match_dual_gemm,peep:other", "-peep:match_dual_gemm=off"), ("peep:other", "")],
)
def test_fused_gate_up_kernel_is_turned_off_when_the_knob_is_listed(routes, route):
    trt = pytest.importorskip("tensorrt")

    class Options:
        all_build_routes = routes
        build_route = ""
        profiling_verbosity = None

    options = Options()
    QuantContext({}).configure(options)
    assert options.build_route == route
    assert options.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


@pytest.mark.parametrize("quantization_name", ["int8", "nvfp4", "fp4"])
def test_build_rejects_unsupported_quantization(tmp_path, quantization_name):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "x.bundle",
        family="mllama",
        task="images_text_to_text",
        precision="bf16",
        quantization=quantization_name,
    )
    with pytest.raises(ValueError, match="quantization"):
        build(request, object())


def test_quantized_checkpoint_is_refused_before_weights_are_read():
    raw = json.loads(json.dumps(LLAMA_3_2_11B_VISION))
    raw["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "static"}
    with pytest.raises(ValueError, match="unquantized"):
        ModelConfig.from_dict(raw)


# A tiny Mllama: three text layers (layer 1 is a cross-attention layer) and a
# one-tile vision config whose only role here is the image key count (5).
TINY = {
    "model_type": "mllama",
    "image_token_index": 120,
    "text_config": {
        "cross_attention_layers": [1],
        "hidden_size": 64,
        "intermediate_size": 128,
        "max_position_embeddings": 256,
        "num_attention_heads": 4,
        "num_hidden_layers": 3,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "vocab_size": 120,
        "rope_scaling": {
            "factor": 8.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 64,
            "rope_type": "llama3",
        },
        "rope_theta": 10000.0,
    },
    "vision_config": {
        "attention_heads": 2,
        "hidden_size": 32,
        "image_size": 28,
        "intermediate_layers_indices": [0],
        "intermediate_size": 64,
        "max_num_tiles": 1,
        "num_global_layers": 1,
        "num_hidden_layers": 2,
        "patch_size": 14,
        "vision_output_dim": 64,
    },
}


def _tiny_weights(config):
    """The text tensors ``build_decoder`` reads, random, with canonical names; reads are counted."""
    text = config.text
    rng = np.random.default_rng(0)
    d, hidden = text.head_dim, text.hidden_size
    query, key = text.num_attention_heads * d, text.num_key_value_heads * d

    def matrix(rows, columns):
        return (rng.standard_normal((rows, columns)) / np.sqrt(columns)).astype(np.float32)

    values = {
        "text.embed_tokens.weight": matrix(text.embedding_rows, hidden) * 8,
        "text.norm.weight": np.ones(hidden, np.float32),
        "lm_head.weight": matrix(text.vocab_size, hidden),
    }
    for layer in range(text.num_hidden_layers):
        prefix = f"text.layers.{layer}"
        attn = "cross_attn" if layer in text.cross_attention_layers else "self_attn"
        for name, rows, columns in (
            (f"{attn}.q_proj", query, hidden),
            (f"{attn}.k_proj", key, hidden),
            (f"{attn}.v_proj", key, hidden),
            (f"{attn}.o_proj", hidden, query),
            ("mlp.gate_proj", text.intermediate_size, hidden),
            ("mlp.up_proj", text.intermediate_size, hidden),
            ("mlp.down_proj", hidden, text.intermediate_size),
        ):
            values[f"{prefix}.{name}.weight"] = matrix(rows, columns)
        for name in ("input_layernorm", "post_attention_layernorm"):
            values[f"{prefix}.{name}.weight"] = np.ones(hidden, np.float32)
        if attn == "cross_attn":
            values[f"{prefix}.cross_attn.q_norm.weight"] = np.ones(d, np.float32)
            values[f"{prefix}.cross_attn_attn_gate"] = np.full(1, 0.5, np.float32)
            values[f"{prefix}.cross_attn_mlp_gate"] = np.full(1, 0.5, np.float32)
    return values


@pytest.mark.gpu
def test_tiny_fp8_decoder_has_fp8_weights_and_tracks_bf16(monkeypatch):
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT build requires CUDA")
    from families.mllama.graph import build_decoder

    config = ModelConfig.from_dict(TINY)
    text = config.text
    names = scale_names(text)
    assert len(names) == 2 * 7 + 5
    scales = {name: 0.02 for name in names}
    scales["layer.2.w_down"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda text, norm: scales)
    recipe = decoder_quantization(text, np.ones(64, np.float32), "fp8")
    assert len(recipe.input_scales) == len(names) - 1
    capacity, rows, kv, d = 16, 3, text.num_key_value_heads, text.head_dim
    keys = config.vision.num_vision_tokens
    generator = torch.Generator(device="cuda").manual_seed(0)
    minimum = float(np.finfo(np.float32).min)
    mask = torch.full((1, rows, capacity + rows), minimum, device="cuda")
    mask[0, :, capacity:] = torch.triu(torch.full((rows, rows), minimum, device="cuda"), 1)
    phase = (
        torch.arange(rows, device="cuda", dtype=torch.float32)[:, None]
        * torch.linspace(1, 0.01, d // 2, device="cuda")[None]
    )
    inputs = {
        "input_ids": torch.tensor([5, 120, 42], dtype=torch.int32, device="cuda"),
        "rope_cos": torch.cat([phase.cos()] * 2, 1).contiguous(),
        "rope_sin": torch.cat([phase.sin()] * 2, 1).contiguous(),
        "attention_mask": mask,
        "cross_attention_rows": torch.tensor([[0.0], [1.0], [1.0]], device="cuda"),
        "vision_tokens": torch.tensor([keys], dtype=torch.int32, device="cuda"),
    }
    for layer in text.self_attention_layers:
        for kind in ("k", "v"):
            inputs[f"cache_{kind}_{layer}"] = torch.zeros(
                kv, capacity, d, dtype=torch.bfloat16, device="cuda"
            )
    for layer in text.cross_attention_layers:
        for kind in ("k", "v"):
            inputs[f"cross_{kind}_{layer}"] = torch.randn(
                kv, keys, d, generator=generator, device="cuda"
            ).to(torch.bfloat16)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    logits = {}
    for name, quant in (("bf16", None), ("fp8", recipe)):
        plan = build_decoder(config, _tiny_weights(config), capacity, quant=quant)
        engine = runtime.deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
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
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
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
