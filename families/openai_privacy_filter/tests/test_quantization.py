# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the privacy-filter experts: recipe, scales, rejected inputs, tiny engine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from families.openai_privacy_filter import calibrate_scales, quantization
from families.openai_privacy_filter.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    STEMS,
    WEIGHT_SCALE_FLOOR,
    final_norm_head,
    fp8_recipe,
    quantize_fp8_columns,
    scale_key,
)

from .test_support import _CONFIG, _request

SCALES_PATH = Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME
SCALES = json.loads(SCALES_PATH.read_text(encoding="utf-8"))
KEY = "openai_privacy_filter-h640-l8-e128-i640"
PUBLISHED = SimpleNamespace(
    hidden_size=640, num_hidden_layers=8, num_local_experts=128, intermediate_size=640
)


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(640, np.float32)
    norm[:8] = SCALES[KEY]["final_norm_head"] if head is None else head
    return norm


def test_column_scale_is_amax_over_448_and_round_trips():
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((64, 48)).astype(np.float32) * np.linspace(0.01, 3.0, 48)
    packed, scale = quantize_fp8_columns(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale.dtype == np.float32 and scale.shape == (48,)
    np.testing.assert_allclose(scale, np.abs(weight).max(axis=0) / FP8_E4M3_MAX, rtol=1e-6)
    import ml_dtypes

    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits (relative error at most 2**-4); subnormals are spaced 2**-9.
    assert np.all(np.abs(restored - weight) <= np.abs(weight) * 2.0**-4 + scale * 2.0**-10)
    assert np.allclose(np.abs(restored).max(axis=0), np.abs(weight).max(axis=0), rtol=1e-6)


def test_column_scale_has_a_floor_for_zero_columns():
    weight = np.zeros((16, 4), np.float32)
    weight[:, 1] = 1e-12
    packed, scale = quantize_fp8_columns(weight)
    assert np.all(scale == np.float32(WEIGHT_SCALE_FLOOR))
    assert not np.any(packed[:, 0])


@pytest.mark.parametrize(
    "weight", (np.full((4, 4), np.nan, np.float32), np.ones((2, 4, 4), np.float32))
)
def test_nonfinite_or_non_matrix_weights_are_rejected(weight):
    with pytest.raises(ValueError):
        quantize_fp8_columns(weight)


def test_scale_file_covers_every_layer_of_the_published_model():
    assert scale_key(PUBLISHED) == KEY
    scales = SCALES[KEY]["scales"]
    expected = {f"layer.{layer}.{stem}" for layer in range(8) for stem in STEMS}
    assert set(scales) == expected
    assert all(isinstance(value, float) and 0 < value < 1 for value in scales.values())
    assert len(SCALES[KEY]["final_norm_head"]) == 8


def test_fp8_recipe_quantizes_the_expert_gate_up_of_every_layer():
    recipe = fp8_recipe(PUBLISHED, _norm())
    assert recipe.input_scales == SCALES[KEY]["scales"]
    assert recipe.quantized("layer.0.expert_gate_up")
    assert recipe.quantized("layer.7.expert_gate_up")
    assert not recipe.quantized("layer.8.expert_gate_up")
    assert not recipe.quantized("layer.0.expert_down")


def test_other_configs_and_other_checkpoints_are_rejected():
    with pytest.raises(NotImplementedError, match="calibrate_scales.py"):
        fp8_recipe(SimpleNamespace(**{**vars(PUBLISHED), "num_hidden_layers": 4}), _norm())
    with pytest.raises(NotImplementedError, match="no calibrated"):
        fp8_recipe(PUBLISHED, _norm(head=[2.0] * 8))
    assert final_norm_head(_norm()) == SCALES[KEY]["final_norm_head"]


@pytest.mark.parametrize("value", (None, 0.0, -1.0, float("inf"), True, "0.1"))
def test_missing_or_invalid_scale_entries_are_rejected(tmp_path, value):
    entry = json.loads(json.dumps(SCALES[KEY]))
    if value is None:
        del entry["scales"]["layer.3.expert_gate_up"]
    else:
        entry["scales"]["layer.3.expert_gate_up"] = value
    path = tmp_path / ACTIVATION_SCALES_FILENAME
    path.write_text(json.dumps({KEY: entry}), encoding="utf-8")
    with pytest.raises(ValueError, match="layer.3.expert_gate_up"):
        fp8_recipe(PUBLISHED, _norm(), path)


def test_calibration_names_and_documents():
    assert calibrate_scales.scale_name("model.layers.3.mlp.experts") == "layer.3.expert_gate_up"
    for name in (
        "model.layers.3.mlp",
        "model.layers.3.mlp.router",
        "model.layers.3.self_attn.q_proj",
        "model.layers.3.mlp.experts.down_proj",
        "score",
    ):
        assert calibrate_scales.scale_name(name) is None

    def tokenizer(text):
        return {"input_ids": [len(text)] * len(text)}

    documents = calibrate_scales.documents(tokenizer, ["abc", "defgh"], 4)
    # "\n\nabc" (5 ids) + "\n\ndefgh" (7 ids) -> 12 ids in documents of 4.
    assert [len(ids) for ids in documents] == [4, 4, 4]
    assert calibrate_scales.documents(tokenizer, ["a"], 8) == [[3, 3, 3]]


def _write_checkpoint(tmp_path, **extra):
    (tmp_path / "config.json").write_text(json.dumps({**_CONFIG, **extra}), encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")


@pytest.mark.parametrize(
    "overrides, message",
    (
        ({"precision": "fp32", "quantization": "fp8"}, "fp16 or bf16"),
        ({"precision": "fp16", "quantization": "int8"}, "none or fp8"),
        ({"precision": "fp16", "quantization": "nvfp4"}, "none or fp8"),
    ),
)
def test_build_rejects_unsupported_quantization_requests(tmp_path, overrides, message):
    from families.openai_privacy_filter import model

    _write_checkpoint(tmp_path)
    with pytest.raises(ValueError, match=message):
        model.build(_request(tmp_path, **overrides), SimpleNamespace())


def test_build_rejects_an_already_quantized_checkpoint(tmp_path):
    from families.openai_privacy_filter import model

    _write_checkpoint(tmp_path, quantization_config={"quant_method": "modelopt"})
    with pytest.raises(ValueError, match="already quantized"):
        model.build(_request(tmp_path, precision="fp16", quantization="fp8"), SimpleNamespace())


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engine_has_fp8_expert_weights_and_tracks_fp16():
    import torch
    import tensorrt as trt

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.openai_privacy_filter.config import ModelConfig
    from families.openai_privacy_filter.graph import INPUT_NAME, OUTPUT_NAME, build_network
    from families.openai_privacy_filter.quantization import QuantContext
    from families.openai_privacy_filter.weights import LayerWeights, ModelWeights

    raw = {
        **_CONFIG,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 32,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "vocab_size": 50,
        "sliding_window": 4,
    }
    config = ModelConfig.from_raw(raw)
    rng = np.random.default_rng(0)

    def normal(*shape):
        return (rng.standard_normal(shape) / np.sqrt(shape[-2] if len(shape) > 1 else 1)).astype(
            np.float32
        )

    hidden, experts, inner = 64, 8, 32
    layers = tuple(
        LayerWeights(
            input_norm=np.ones(hidden, np.float32),
            q_weight=normal(hidden, 64),
            q_bias=np.zeros(64, np.float32),
            k_weight=normal(hidden, 32),
            k_bias=np.zeros(32, np.float32),
            v_weight=normal(hidden, 32),
            v_bias=np.zeros(32, np.float32),
            o_weight=normal(64, hidden),
            o_bias=np.zeros(hidden, np.float32),
            sinks=np.zeros(4, np.float32),
            post_attention_norm=np.ones(hidden, np.float32),
            router_weight=normal(hidden, experts),
            router_bias=np.zeros(experts, np.float32),
            gate_up_weight=normal(hidden, experts * 2 * inner),
            gate_up_bias=np.zeros((experts, 2 * inner), np.float32),
            down_weight=normal(experts, inner, hidden),
            down_bias=np.zeros((experts, hidden), np.float32),
        )
        for _ in range(2)
    )
    weights = ModelWeights(
        embedding=rng.standard_normal((50, hidden)).astype(np.float32),
        layers=layers,
        final_norm=np.ones(hidden, np.float32),
        score_weight=normal(hidden, 5),
        score_bias=np.zeros(5, np.float32),
    )
    recipe = QuantContext(
        {"layer.0.expert_gate_up": 6.0 / 448, "layer.1.expert_gate_up": 8.0 / 448}
    )
    logger = trt.Logger(trt.Logger.WARNING)
    ids = torch.tensor([3, 17, 4, 9, 22, 41, 7, 1, 30, 12], dtype=torch.int32, device="cuda")
    logits = {}
    for name, quant in (("fp16", None), ("fp8", recipe)):
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        builder_config = builder.create_builder_config()
        if quant is not None:
            quant.configure(builder_config)
        graph = build_network(network, config, weights, 16, trt.float16, quant)
        profile = builder.create_optimization_profile()
        profile.set_shape(INPUT_NAME, (1,), (10,), (16,))
        builder_config.add_optimization_profile(profile)
        plan = builder.build_serialized_network(network, builder_config)
        del graph
        assert plan is not None
        engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        context.set_input_shape(INPUT_NAME, (10,))
        out = torch.empty((10, 5), dtype=torch.float32, device="cuda")
        context.set_tensor_address(INPUT_NAME, ids.data_ptr())
        context.set_tensor_address(OUTPUT_NAME, out.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        logits[name] = out.cpu()
        if quant is not None:
            info = (
                engine.create_engine_inspector()
                .get_engine_information(trt.LayerInformationFormat.JSON)
                .lower()
            )
            assert "fp8" in info
    assert torch.isfinite(logits["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(
        logits["fp8"].flatten(), logits["fp16"].flatten(), dim=0
    )
    assert cosine > 0.99
