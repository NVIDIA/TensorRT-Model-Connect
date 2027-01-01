# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 weight quantization and the quantization option of the Cohere build."""

import numpy as np
import pytest
import torch

from families.cohere.quantization import (
    FP8_E4M3_MAX,
    PROJECTIONS,
    SCALE_FLOOR,
    FP8Weight,
    check_quantization,
    quantize_fp8_weight,
)


def _decode(weight: FP8Weight) -> np.ndarray:
    values = torch.from_numpy(weight.packed).view(torch.float8_e4m3fn).float().numpy()
    return values * weight.scale


def test_fp8_weight_scale_and_round_trip():
    rng = np.random.default_rng(0)
    weight = rng.normal(0.0, 0.02, (48, 32)).astype(np.float16)
    weight[3, 7] = -0.5
    quantized = quantize_fp8_weight(weight)
    assert quantized.packed.dtype == np.uint8 and quantized.packed.shape == weight.shape
    assert quantized.scale == pytest.approx(0.5 / FP8_E4M3_MAX)
    decoded = _decode(quantized)
    # The largest magnitude maps to the largest e4m3 value exactly.
    assert decoded[3, 7] == pytest.approx(-0.5)
    # e4m3 keeps three mantissa bits: relative error at most 2**-4 above the subnormals.
    reference = weight.astype(np.float32)
    normal = np.abs(reference) >= 2.0**-6 * quantized.scale
    assert np.all(np.abs(decoded - reference)[normal] <= np.abs(reference)[normal] * 2.0**-4)


def test_fp8_zero_weight_gets_the_scale_floor():
    quantized = quantize_fp8_weight(np.zeros((16, 16), np.float16))
    assert quantized.scale == SCALE_FLOOR
    assert not quantized.packed.any()


def test_fp8_rejects_non_finite_weights():
    weight = np.zeros((16, 16), np.float16)
    weight[0, 0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        quantize_fp8_weight(weight)


@pytest.mark.parametrize("value", [None, "none"])
def test_unquantized_build(value):
    assert check_quantization(value) is None


def test_quantization_names():
    assert check_quantization("fp8") == "fp8"
    for value in ("nvfp4", "int8", "FP8"):
        with pytest.raises(ValueError, match="Cohere supports quantization"):
            check_quantization(value)


def test_fp8_load_quantizes_every_projection_and_nothing_else(tmp_path):
    from safetensors.numpy import save_file

    from families.cohere.config import load_config
    from families.cohere.tests.test_checkpoint import write_config
    from families.cohere.weights import load_weights

    write_config(tmp_path)
    config = load_config(tmp_path)
    rng = np.random.default_rng(1)
    hidden, kv, mlp = config.hidden_size, config.kv_size, config.intermediate_size
    shapes = {
        "model.embed_tokens.weight": (config.vocab_size, hidden),
        "model.norm.weight": (hidden,),
        "model.layers.0.input_layernorm.weight": (hidden,),
        "model.layers.0.self_attn.q_proj.weight": (config.attention_size, hidden),
        "model.layers.0.self_attn.k_proj.weight": (kv, hidden),
        "model.layers.0.self_attn.v_proj.weight": (kv, hidden),
        "model.layers.0.self_attn.o_proj.weight": (hidden, config.attention_size),
        "model.layers.0.mlp.gate_proj.weight": (mlp, hidden),
        "model.layers.0.mlp.up_proj.weight": (mlp, hidden),
        "model.layers.0.mlp.down_proj.weight": (hidden, mlp),
    }
    tensors = {name: rng.normal(0, 0.1, shape).astype(np.float16) for name, shape in shapes.items()}
    save_file(tensors, str(tmp_path / "model.safetensors"))

    fp16 = load_weights(tmp_path, config)
    fp8 = load_weights(tmp_path, config, "fp8")
    layer16, layer8 = fp16.layers[0], fp8.layers[0]
    for field in PROJECTIONS:
        original, quantized = getattr(layer16, field), getattr(layer8, field)
        assert isinstance(original, np.ndarray) and isinstance(quantized, FP8Weight)
        assert quantized.packed.shape == original.shape
        assert np.allclose(_decode(quantized), original, rtol=2.0**-4, atol=quantized.scale)
    np.testing.assert_array_equal(layer8.input_norm, layer16.input_norm)
    np.testing.assert_array_equal(fp8.embedding, fp16.embedding)
    np.testing.assert_array_equal(fp8.final_norm, fp16.final_norm)
    with pytest.raises(ValueError, match="Cohere supports quantization"):
        load_weights(tmp_path, config, "nvfp4")
