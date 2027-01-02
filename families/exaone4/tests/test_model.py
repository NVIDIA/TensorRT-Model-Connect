# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.exaone4.model import engine_groups, load_weights, required_shapes, validate_config


def _config():
    return {
        "model_type": "exaone4",
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 83,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "max_position_embeddings": 32,
        "sliding_window": 3,
        "layer_types": ["sliding_attention"] * 3
        + ["full_attention"]
        + ["sliding_attention"] * 3
        + ["full_attention"],
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-5,
    }


def test_engine_partition_preserves_the_complete_checkpoint():
    config = _config()
    groups = list(engine_groups(config))
    assigned = [name for group in groups for name in group[-1]]
    assert len(assigned) == len(set(assigned))
    shapes = required_shapes(config)
    assert set(assigned) == set(shapes)
    embedding, first_block, second_block, head = groups
    assert embedding == ("embedding.plan", "embedding", 0, 0, {"model.embed_tokens.weight"})
    assert head == ("head.plan", "head", 0, 0, {"model.norm.weight", "lm_head.weight"})
    for group, first, last in ((first_block, 0, 4), (second_block, 4, 8)):
        assert group[:4] == (f"block_{first}.plan", "block", first, last)
        assert group[-1] == {
            name
            for name in shapes
            if name.startswith("model.layers.") and first <= int(name.split(".")[2]) < last
        }


@pytest.mark.parametrize("fields", [
    {}, {"bos_token_id": None}, {"bos_token_id": -1}, {"bos_token_id": 83}, {"bos_token_id": True},
])
def test_config_rejects_invalid_bos_token_id(fields):
    config = _config()
    del config["bos_token_id"]
    config.update(fields)
    with pytest.raises(ValueError, match="bos_token_id"):
        validate_config(config)


def test_hybrid_geometry_rejects_missing_types_and_wrong_head_norms():
    config = _config()
    config["layer_types"] = config["layer_types"][:-1]
    with pytest.raises(ValueError, match="local/global"):
        validate_config(config)
    shapes = required_shapes(_config())
    assert shapes["model.layers.0.self_attn.q_norm.weight"] == (8,)
    assert shapes["model.layers.0.post_feedforward_layernorm.weight"] == (32,)


def test_index_rejects_missing_tensors_and_unsafe_shard_paths(tmp_path):
    config = _config()
    names = {"model.embed_tokens.weight"}
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {}}))
    with pytest.raises(ValueError, match="omits"):
        load_weights(tmp_path, config, names)
    index.write_text(json.dumps({"weight_map": {name: "../weights.safetensors" for name in names}}))
    with pytest.raises(ValueError, match="unsafe"):
        load_weights(tmp_path, config, names)


def test_mxfp8_blocks_use_power_of_two_scales_without_clipping():
    import ml_dtypes
    import numpy as np

    from families.exaone4.model import quantize_mxfp8_blocks

    weight = np.random.default_rng(4).standard_normal((3, 96), dtype=np.float32)
    weight[1, 32:64] = 0
    weight[2, :32] *= 1e4
    codes, exponents = quantize_mxfp8_blocks(weight)
    assert codes.shape == weight.shape and exponents.shape == (3, 3)
    assert exponents.dtype == np.uint8 and exponents[1, 1] == 127
    scale = np.exp2(exponents.astype(np.float32) - 127)
    values = codes.view(ml_dtypes.float8_e4m3fn).astype(np.float32).reshape(3, 3, 32)
    assert np.isfinite(values).all() and np.abs(values).max() <= 448
    decoded = (values * scale[..., None]).reshape(weight.shape)
    assert np.all(
        np.abs(decoded - weight) <= np.abs(weight) / 16 + np.repeat(scale, 32, 1) * 2.0**-9
    )
    with pytest.raises(ValueError, match="multiples of 32"):
        quantize_mxfp8_blocks(np.ones((2, 48), np.float32))


def test_quantized_builds_require_bf16_and_the_bf16_checkpoint():
    from families.exaone4.model import compile_engine

    config = _config()
    for precision, quantization in (("fp32", "mxfp8"), ("fp16", "none"), ("bf16", "fp8")):
        with pytest.raises(ValueError, match="exaone4"):
            compile_engine(config, {}, 8, "head", precision=precision, quantization=quantization)
    config["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    with pytest.raises(ValueError, match="pre-quantized"):
        validate_config(config)


@pytest.mark.parametrize("quantization", ["none", "mxfp8"])
def test_reduced_precision_blocks_follow_the_fp32_block(quantization):
    import ml_dtypes
    import numpy as np
    import tensorrt as trt
    import torch

    from families.exaone4.model import compile_engine

    # MXFP8 needs at least two 32-wide blocks per projection input.
    config = _config() | {"hidden_size": 64, "head_dim": 16, "intermediate_size": 96}
    rng = np.random.default_rng(7)
    weights = {
        name: (
            rng.standard_normal(shape, dtype=np.float32) / np.sqrt(shape[-1])
            if len(shape) == 2
            else 1 + 0.1 * rng.standard_normal(shape, dtype=np.float32)
        )
        .astype(ml_dtypes.bfloat16)
        .astype(np.float32)
        for name, shape in required_shapes(config).items()
        if name.startswith("model.layers.")
    }
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    inputs = {
        "hidden": torch.from_numpy(rng.standard_normal((1, 64), dtype=np.float32)).cuda(),
        "position": torch.tensor([5], dtype=torch.int32, device="cuda"),
    }
    for layer in range(4):
        for component in "kv":
            inputs[f"past_{component}_{layer}"] = torch.randn(16, 32, device="cuda")
    outputs = []
    for build_precision, build_quantization in (("fp32", "none"), ("bf16", quantization)):
        engine = runtime.deserialize_cuda_engine(
            compile_engine(
                config,
                weights,
                16,
                "block",
                0,
                4,
                precision=build_precision,
                quantization=build_quantization,
            )
        )
        context = engine.create_execution_context()
        output = torch.empty(1, 64, device="cuda")
        tensors = dict(inputs, next_hidden=output)
        for layer in range(4):
            for component in "kv":
                tensors[f"present_{component}_{layer}"] = torch.empty(16, 32, device="cuda")
        for name, tensor in tensors.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs.append(output[0].cpu())
    reference, actual = outputs
    assert torch.isfinite(actual).all()
    assert torch.nn.functional.cosine_similarity(actual, reference, dim=0) > 0.99
    assert not torch.equal(actual, reference)
