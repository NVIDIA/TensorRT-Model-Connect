# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization: weight scales, build-time calibration, recipe, refusals, engine."""

import json
from dataclasses import replace

import ml_dtypes
import numpy as np
import pytest

from families.visual_bert import quantization
from families.visual_bert.tests.test_model import _config, _run_plan, _tiny_config, _tiny_weights
from tools.variant_coverage import covers_variant


def test_weight_scale_is_amax_over_448_and_round_trips():
    weight = np.linspace(-3.0, 2.0, 64, dtype=np.float32).reshape(8, 8)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert scale == pytest.approx(3.0 / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 of each value.
    assert np.all(np.abs(restored - weight) <= np.abs(weight) * 2**-4 + 1e-6)


def test_zero_weight_has_no_scale():
    with pytest.raises(ValueError, match="amax"):
        quantization.quantize_fp8_weight(np.zeros((4, 4), np.float32))


def test_calibration_inputs_are_deterministic_and_inside_the_model_config():
    config = _tiny_config()
    first, second = quantization.calibration_inputs(config), quantization.calibration_inputs(config)
    assert len(first) == 68
    for (ids, features), (ids2, features2) in zip(first, second, strict=True):
        np.testing.assert_array_equal(ids, ids2)
        np.testing.assert_array_equal(features, features2)
        assert 8 <= len(ids) <= config.positions
        assert (ids[0], ids[-1]) == (101, 102) and ids.max() < config.vocab
        assert ids[1:-1].min() >= 103
        assert features.shape[1] == config.visual_width and np.isfinite(features).all()
    assert any((ids == 103).any() for ids, _ in first)
    assert any(features.min() >= 0 for _, features in first)
    assert any(features.min() < 0 for _, features in first)


def test_calibration_matches_transformers_inputs():
    import torch
    from transformers import VisualBertConfig, VisualBertForPreTraining

    config = _tiny_config()
    weights = _tiny_weights(config)
    hf_config = VisualBertConfig(
        vocab_size=config.vocab,
        hidden_size=config.hidden,
        num_hidden_layers=config.layers,
        num_attention_heads=config.heads,
        intermediate_size=config.intermediate,
        max_position_embeddings=config.positions,
        type_vocab_size=config.type_vocab,
        visual_embedding_dim=config.visual_width,
        layer_norm_eps=config.epsilon,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    model = VisualBertForPreTraining(hf_config).eval()
    missing, unexpected = model.load_state_dict(weights, strict=False)
    assert not unexpected and set(missing) <= {
        "visual_bert.embeddings.position_ids",
        "cls.predictions.bias",
    }
    samples = quantization.calibration_inputs(config)[:6]
    expected = dict.fromkeys(quantization.module_names(config.layers), 0.0)
    modules = dict(model.named_modules())

    def hook(name):
        def record(_, inputs):
            expected[name] = max(expected[name], float(inputs[0].abs().max()))

        return record

    handles = [modules[name].register_forward_pre_hook(hook(name)) for name in expected]
    with torch.inference_mode():
        for ids, features in samples:
            model(
                input_ids=torch.as_tensor(ids[None], dtype=torch.long),
                visual_embeds=torch.as_tensor(features[None]),
            )
    for handle in handles:
        handle.remove()
    actual = quantization.calibrate_input_amax(config, weights, samples)
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert actual[name] == pytest.approx(value, rel=1e-4), name


def test_every_projection_gets_fp8_weight_and_input_scale():
    config = _tiny_config()
    weights = _tiny_weights(config)
    context = quantization.build_quant_context(config, weights, "fp8")
    assert set(context.projections) == set(quantization.module_names(config.layers))
    assert len(context.projections) == 5 * config.layers
    layer = "visual_bert.encoder.layer.1"
    item = context.projections[f"{layer}.intermediate.dense"]
    matrix = weights[f"{layer}.intermediate.dense.weight"].numpy()
    assert item.packed.shape == matrix.T.shape
    assert item.weight_scale == pytest.approx(np.abs(matrix).max() / 448.0)
    assert item.input_scale > 0
    for name in ("attention.output.dense", "pooler.dense"):
        assert not context.should_quantize(f"{layer}.{name}")
    halved = quantization.build_quant_context(config, weights, "fp8", input_scale_multiplier=0.5)
    assert halved.projections[f"{layer}.intermediate.dense"].input_scale == pytest.approx(
        item.input_scale / 2
    )


def test_refusals():
    config = _tiny_config()
    weights = _tiny_weights(config)
    with pytest.raises(ValueError, match="MASK"):
        quantization.calibration_inputs(replace(config, vocab=100))
    with pytest.raises(NotImplementedError, match="fp8"):
        quantization.build_quant_context(config, weights, "nvfp4")
    with pytest.raises(ValueError, match="already quantized"):
        quantization.build_quant_context(
            config, weights | {"x.weight_scale": weights["cls.seq_relationship.bias"]}, "fp8"
        )


@pytest.mark.parametrize(
    "precision, quantization_name",
    [("fp32", "fp8"), ("fp16", "nvfp4"), ("bf16", "fp8")],
)
def test_build_refuses_unsupported_quantization(tmp_path, precision, quantization_name):
    from tensorrt_model_connect import BuildRequest

    from families.visual_bert.model import build
    from families.visual_bert.support import TASK

    (tmp_path / "config.json").write_text(json.dumps(_config()), encoding="utf-8")
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "output.bundle",
        family="visual_bert",
        task=TASK,
        precision=precision,
        quantization=quantization_name,
    )
    with pytest.raises(ValueError, match="fp16"):
        build(request, None)


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16", quantization="fp8")
def test_fp8_plan_runs_close_to_fp16_plan():
    import tensorrt as trt
    import torch

    from families.visual_bert.network import build_plan

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for TensorRT graph test")
    config = _tiny_config()
    weights = _tiny_weights(config)
    context = quantization.build_quant_context(config, weights, "fp8")
    half = build_plan(config, weights, 16, 8, precision="fp16", verbose=False)
    fp8 = build_plan(config, weights, 16, 8, precision="fp16", quant_ctx=context, verbose=False)
    inspector = (
        trt.Runtime(trt.Logger(trt.Logger.WARNING))
        .deserialize_cuda_engine(fp8)
        .create_engine_inspector()
    )
    assert "FP8" in inspector.get_engine_information(trt.LayerInformationFormat.JSON).upper()
    rng = np.random.default_rng(4)
    ids = [5, 17, 33, 2, 60, 9]
    regions = rng.standard_normal((3, config.visual_width))
    for actual, expected in zip(
        _run_plan(fp8, config, ids, regions), _run_plan(half, config, ids, regions), strict=True
    ):
        assert np.isfinite(actual).all()
        cosine = (actual * expected).sum(-1) / (
            np.linalg.norm(actual, axis=-1) * np.linalg.norm(expected, axis=-1)
        )
        assert cosine.min() > 0.98
    with pytest.raises(ValueError, match="needs precision fp16"):
        build_plan(config, weights, 16, 8, precision="fp32", quant_ctx=context, verbose=False)
