# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the FP8 recipe, its calibrated scale table and the FP8 GEMM rewrite."""

from dataclasses import replace
import json
import math

import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest

from families.kandinsky5 import quantization
from families.kandinsky5.model import build


def test_recipe_is_the_feed_forward_input_of_every_image_block():
    names = quantization.projection_names()
    assert len(names) == 50 == len(set(names))
    assert all(name.endswith(".feed_forward.in_layer") for name in names)


def test_shipped_scale_table_matches_the_recipe():
    scales = quantization.load_activation_scales()
    assert set(scales) == set(quantization.projection_names())
    assert all(math.isfinite(value) and value > 0 for value in scales.values())


def test_scale_table_must_match_the_recipe(tmp_path):
    path = tmp_path / "scales.json"
    scales = {name: 0.01 for name in quantization.projection_names()[1:]}
    path.write_text(json.dumps({quantization.MODEL_KEY: scales}))
    with pytest.raises(ValueError, match="does not match the recipe"):
        quantization.load_activation_scales(path)
    path.write_text(json.dumps({"other": scales}))
    with pytest.raises(NotImplementedError, match="no calibrated FP8"):
        quantization.load_activation_scales(path)
    scales = {name: 0.01 for name in quantization.projection_names()}
    scales[quantization.projection_names()[0]] = 0.0
    path.write_text(json.dumps({quantization.MODEL_KEY: scales}))
    with pytest.raises(ValueError, match="finite and positive"):
        quantization.load_activation_scales(path)


def test_weight_round_trip_uses_a_bfloat16_scale():
    torch = pytest.importorskip("torch")
    weight = np.random.default_rng(0).standard_normal((32, 64)).astype(np.float32)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == quantization.bfloat16_value(scale)
    restored = torch.from_numpy(packed).view(torch.float8_e4m3fn).float().numpy() * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() * 2**-3


@pytest.mark.parametrize("value", [None, "none"])
def test_unquantized_builds_read_no_weights(value):
    assert quantization.denoiser_fp8(value, None) == {}


def test_unknown_quantization_is_rejected():
    with pytest.raises(ValueError, match="none or fp8"):
        quantization.denoiser_fp8("nvfp4", None)


@pytest.mark.parametrize(
    "change", [{"quantization": "fp8", "precision": "fp32"}, {"quantization": "int8"}]
)
def test_unsupported_quantized_profiles_are_rejected(tmp_path, change):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="kandinsky5",
        task="text_to_image",
        precision="bf16",
    )
    with pytest.raises(NotImplementedError):
        build(replace(request, **change), None)


def test_fp8_gemm_replaces_the_recipe_matmul():
    trt = pytest.importorskip("tensorrt")
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    x = network.add_input("x", trt.bfloat16, (1, 4, 16))
    weight = np.zeros((1, 32, 16), dtype=np.float32)
    constant = network.add_constant(weight.shape, weight).get_output(0)
    constant = network.add_cast(constant, trt.bfloat16).get_output(0)
    product = network.add_matrix_multiply(
        x, trt.MatrixOperation.NONE, constant, trt.MatrixOperation.TRANSPOSE
    )
    product.name = "/graph/model/visual_transformer_blocks.3/feed_forward/in_layer/MatMul"
    consumer = network.add_activation(product.get_output(0), trt.ActivationType.RELU)
    network.mark_output(consumer.get_output(0))
    name = "visual_transformer_blocks.3.feed_forward.in_layer"
    rng = np.random.default_rng(1)
    projections = {name: (rng.standard_normal((32, 16)).astype(np.float32), 0.05)}

    anchors = quantization.bind_fp8(network, projections)

    assert anchors
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    replacement = next(layer for layer in layers if layer.name == product.name + "/fp8")
    assert consumer.get_input(0).name == replacement.get_output(0).name
    assert sum(layer.type == trt.LayerType.QUANTIZE for layer in layers) == 1
    assert sum(layer.type == trt.LayerType.DEQUANTIZE for layer in layers) == 2

    with pytest.raises(ValueError, match="found no GEMM"):
        quantization.bind_fp8(
            network, {"visual_transformer_blocks.4.feed_forward.in_layer": projections[name]}
        )


def test_calibration_prompts_are_filtered_and_shuffled_deterministically(tmp_path, monkeypatch):
    import huggingface_hub

    from families.kandinsky5 import calibrate_fp8_scales

    table = tmp_path / "PartiPrompts.tsv"
    rows = [
        "Prompt\tCategory",
        "a red ceramic bowl on a table\tA",
        "a red ceramic bowl on a table\tA",
        "short\tA",
        "caf\u00e9 terrace at night in the rain\tA",
        "a quiet mountain lake at sunrise\tB",
    ]
    table.write_text("\n".join(rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *args, **kwargs: str(table))
    prompts = calibrate_fp8_scales.parti_prompts()
    assert sorted(prompts) == ["a quiet mountain lake at sunrise", "a red ceramic bowl on a table"]
    assert prompts == calibrate_fp8_scales.parti_prompts()
