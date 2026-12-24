# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ViT-MAE FP8: weight scaling, scale table checks, calibration tool and a tiny FP8 engine."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from tensorrt_model_connect import BuildRequest  # noqa: E402

from .. import calibrate_fp8_scales, model, quantization  # noqa: E402
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)

BASE_CONFIG = {
    "hidden_size": 768,
    "num_hidden_layers": 12,
    "intermediate_size": 3072,
    "patch_size": 16,
    "image_size": 224,
    "mask_ratio": 0.75,
}
TINY_CONFIG = {
    "model_type": "vit_mae",
    "hidden_size": 32,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "intermediate_size": 48,
    "image_size": 16,
    "patch_size": 4,
    "num_channels": 3,
    "mask_ratio": 0.75,
    "hidden_act": "gelu",
    "layer_norm_eps": 1e-12,
    "qkv_bias": True,
}


def _tiny_weights(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        name: rng.normal(0.0, 0.2, shape).astype(np.float32)
        for name, shape in model.required_shapes(TINY_CONFIG).items()
    }


def _table(config, weights, value=0.01):
    return {scale_key(config, weights): {name: value for name in projections(config)}}


def test_weight_scale_is_amax_over_448_and_round_trips():
    weight = np.random.default_rng(1).normal(0.0, 0.05, (64, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448.0)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: a relative step of at most 2**-4 for normal values.
    assert np.abs(restored - weight).max() <= np.abs(weight).max() * 2**-4
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((4, 4), np.float32))


def test_projection_names_cover_every_encoder_layer():
    names = projections(BASE_CONFIG)
    assert len(names) == 72
    assert names[0] == "vit.encoder.layer.0.attention.attention.query"
    assert names[-1] == "vit.encoder.layer.11.output.dense"


def test_scale_key_holds_model_config_and_weight_fingerprint():
    weights = _tiny_weights()
    key = scale_key(TINY_CONFIG, weights)
    assert key.startswith("vit_mae-h32-l2-i48-p4-s16-m0.75-w")
    assert scale_key(TINY_CONFIG, _tiny_weights(seed=1)) != key


def test_committed_table_covers_the_base_checkpoint():
    table = json.loads(
        (Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert len(table) == 1
    key, scales = next(iter(table.items()))
    assert key.startswith("vit_mae-h768-l12-i3072-p16-s224-m0.75-w")
    assert sorted(scales) == sorted(projections(BASE_CONFIG))
    assert all(value is None or (np.isfinite(value) and value > 0) for value in scales.values())


def test_context_reads_the_table_and_skips_null_entries(monkeypatch):
    weights = _tiny_weights()
    table = _table(TINY_CONFIG, weights)
    name = projections(TINY_CONFIG)[0]
    table[scale_key(TINY_CONFIG, weights)][name] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: table[key])
    context = make_quant_context(weights, TINY_CONFIG, "fp8")
    assert not context.should_quantize(name)
    assert len(context.input_scales) == len(projections(TINY_CONFIG)) - 1


@pytest.mark.parametrize("change", ["missing", "unused", "negative", "nan"])
def test_context_rejects_a_table_that_does_not_match(monkeypatch, change):
    weights = _tiny_weights()
    table = _table(TINY_CONFIG, weights)
    scales = table[scale_key(TINY_CONFIG, weights)]
    name = projections(TINY_CONFIG)[0]
    if change == "missing":
        del scales[name]
    elif change == "unused":
        scales["vit.encoder.layer.9.output.dense"] = 0.01
    else:
        scales[name] = -1.0 if change == "negative" else float("nan")
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: table[key])
    with pytest.raises(ValueError):
        make_quant_context(weights, TINY_CONFIG, "fp8")


def test_unknown_checkpoint_names_the_calibration_tool():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        make_quant_context(_tiny_weights(), TINY_CONFIG, "fp8")
    with pytest.raises(NotImplementedError, match="nvfp4"):
        make_quant_context(_tiny_weights(), TINY_CONFIG, "nvfp4")


@pytest.mark.parametrize("marker", ["config", "hf_quant_config"])
def test_refuses_an_already_quantized_checkpoint(tmp_path, marker):
    config = {"model_type": "vit_mae"}
    if marker == "config":
        config["quantization_config"] = {"quant_method": "modelopt"}
    else:
        (tmp_path / "hf_quant_config.json").write_text("{}")
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="already quantized"):
        quantization.check_not_quantized(tmp_path)


def test_fp8_needs_the_fp16_precision(tmp_path):
    request = BuildRequest(
        tmp_path,
        tmp_path / "out.bundle",
        "vit_mae",
        "image_to_token_features",
        "fp32",
        quantization="fp8",
    )
    with pytest.raises(NotImplementedError, match="fp16"):
        model.build(request, None)
    with pytest.raises(NotImplementedError, match="quantization"):
        model.build(replace(request, precision="fp16", quantization="nvfp4"), None)
    with pytest.raises(NotImplementedError, match="fp16"):
        model.compile_engine(TINY_CONFIG, _tiny_weights(), precision="fp32", quant_ctx=object())


def test_calibration_tool_maps_module_names_and_marks_outliers():
    assert calibrate_fp8_scales.projection_name(
        "vit.encoder.layer.3.attention.attention.query"
    ) == ("vit.encoder.layer.3.attention.attention.query")
    assert (
        calibrate_fp8_scales.projection_name("vit.layers.3.mlp.fc2")
        == "vit.encoder.layer.3.output.dense"
    )
    assert calibrate_fp8_scales.projection_name("vit.layers.0.attention.o_proj") == (
        "vit.encoder.layer.0.attention.output.dense"
    )
    assert (
        calibrate_fp8_scales.projection_name("vit.embeddings.patch_embeddings.projection") is None
    )
    scales = {f"vit.encoder.layer.{layer}.output.dense": 1.0 for layer in range(4)}
    scales["vit.encoder.layer.2.output.dense"] = 25.0
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert [name for name, value in marked.items() if value is None] == [
        "vit.encoder.layer.2.output.dense"
    ]


def test_calibration_masks_match_the_runtime_visible_patches():
    patches, kept = 196, 49
    for seed in (0, 19, 4294967295):
        scores = np.random.RandomState(seed).randint(0, 2**32, size=patches, dtype=np.uint32)
        visible = np.argsort(scores, kind="stable")[:kept]
        ranks = calibrate_fp8_scales.mask_noise(patches, seed)
        assert np.array_equal(np.argsort(ranks, kind="stable")[:kept], visible)


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engine_runs_close_to_fp16(monkeypatch):
    torch = pytest.importorskip("torch")
    weights = _tiny_weights()
    table = _table(TINY_CONFIG, weights, value=0.02)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: table[key])
    context = make_quant_context(weights, TINY_CONFIG, "fp8")
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    pixels = torch.randn(1, 3, 16, 16, device="cuda")
    visible = torch.tensor([0, 5, 10, 15], dtype=torch.int32, device="cuda")
    outputs = {}
    for name, quant_ctx in (("fp16", None), ("fp8", context)):
        plan = model.compile_engine(TINY_CONFIG, weights, precision="fp16", quant_ctx=quant_ctx)
        engine = runtime.deserialize_cuda_engine(plan)
        execution = engine.create_execution_context()
        out = torch.empty(5, 32, device="cuda")
        for tensor_name, tensor in (
            ("pixel_values", pixels),
            ("visible_indices", visible),
            ("last_hidden_state", out),
        ):
            assert execution.set_tensor_address(tensor_name, tensor.data_ptr())
        assert execution.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs[name] = out
    assert torch.isfinite(outputs["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(outputs["fp8"], outputs["fp16"], dim=-1)
    assert float(cosine.min()) > 0.9
