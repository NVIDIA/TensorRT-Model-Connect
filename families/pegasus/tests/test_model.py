# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pegasus-specific identity, position layout, and build boundary regressions."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.pegasus.model import build, load_weights, sinusoidal_positions, validate_config


def test_unique_pegasus_owner():
    family, support = resolve_family(ModelMetadata(
        config={"model_type": "pegasus", "architectures": ["PegasusForConditionalGeneration"]},
        model_index={}))
    assert family == "pegasus"
    assert support.tasks == ("text_generation",)
    assert support.default_precision == "fp16"


@pytest.mark.parametrize("width", [7, 8, 1024])
def test_positions_match_official_reference(width):
    from transformers.models.pegasus.modeling_pegasus import PegasusSinusoidalPositionalEmbedding
    embedding = PegasusSinusoidalPositionalEmbedding(16, width)
    np.testing.assert_array_equal(sinusoidal_positions(16, width), embedding.create_weight().numpy())
    table = sinusoidal_positions(16, width)
    np.testing.assert_array_equal(table[0, :(width + 1) // 2], 0)
    np.testing.assert_array_equal(table[0, (width + 1) // 2:], 1)


def test_reject_unsupported_profile_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "model.bundle", "pegasus", "text_generation", "fp32")
    for updates in ({"precision": "bf16"}, {"precision": "int8"}, {"task": "encoding"}, {"quantization": "fp8"},
                    {"tensor_parallel_size": 2}, {"dynamic_kv_cache": True}, {"max_batch_size": 2}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **updates), None)


def test_legacy_checkpoint_serialization_and_tied_aliases(tmp_path):
    import torch

    embedding = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    torch.save({"model.shared.weight": embedding}, tmp_path / "pytorch_model.bin",
               _use_new_zipfile_serialization=False)
    weights = load_weights(tmp_path, {"vocab_size": 6, "d_model": 4})
    np.testing.assert_array_equal(weights["model.shared.weight"], embedding.numpy())
    np.testing.assert_array_equal(weights["lm_head.weight"], embedding.numpy())
    np.testing.assert_array_equal(weights["final_logits_bias"], np.zeros((1, 6)))


def test_reject_wrong_geometry_and_position_overflow(tmp_path):
    manifest = json.loads((Path(__file__).parent / "manifests/pegasus-xsum.json").read_text())
    assert len(manifest["hf_revision"]) == 40
    config = {"model_type": "pegasus", "d_model": 8, "vocab_size": 32, "encoder_layers": 1,
              "decoder_layers": 1, "encoder_attention_heads": 2, "decoder_attention_heads": 2,
              "encoder_ffn_dim": 16, "decoder_ffn_dim": 16, "max_position_embeddings": 8,
              "activation_function": "relu", "scale_embedding": True}
    assert validate_config({**config, "eos_token_id": 1})["eos_token_id"] == 1
    with pytest.raises(NotImplementedError, match="scaled token embeddings"):
        validate_config({key: value for key, value in config.items() if key != "scale_embedding"})
    for field in ("decoder_start_token_id", "eos_token_id", "pad_token_id"):
        for invalid in ([1], True, -1, config["vocab_size"]):
            with pytest.raises(ValueError, match=field):
                validate_config({**config, field: invalid})
    with pytest.raises(ValueError, match="heads must divide"):
        validate_config({**config, "encoder_attention_heads": 3})
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="position capacity"):
        build(BuildRequest(tmp_path, tmp_path / "out.bundle", "pegasus", "text_generation", "fp32",
                           max_sequence_length=9), None)


def _tiny_weights(config, seed=0):
    rng = np.random.default_rng(seed)
    width, ffn = config["d_model"], config["encoder_ffn_dim"]
    weights = {"model.shared.weight": rng.normal(0, 1, (config["vocab_size"], width))}
    for side, attentions in (("encoder", ("self_attn",)), ("decoder", ("self_attn", "encoder_attn"))):
        prefix = f"model.{side}.layers.0"
        for attention in attentions:
            for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
                weights[f"{prefix}.{attention}.{projection}.weight"] = rng.normal(0, 0.3, (width, width))
                weights[f"{prefix}.{attention}.{projection}.bias"] = rng.normal(0, 0.1, width)
            weights[f"{prefix}.{attention}_layer_norm.weight"] = rng.normal(1, 0.1, width)
            weights[f"{prefix}.{attention}_layer_norm.bias"] = rng.normal(0, 0.1, width)
        weights[f"{prefix}.fc1.weight"] = rng.normal(0, 0.3, (ffn, width))
        weights[f"{prefix}.fc1.bias"] = rng.normal(0, 0.1, ffn)
        weights[f"{prefix}.fc2.weight"] = rng.normal(0, 0.3, (width, ffn))
        weights[f"{prefix}.fc2.bias"] = rng.normal(0, 0.1, width)
        weights[f"{prefix}.final_layer_norm.weight"] = rng.normal(1, 0.1, width)
        weights[f"{prefix}.final_layer_norm.bias"] = rng.normal(0, 0.1, width)
        weights[f"model.{side}.layer_norm.weight"] = rng.normal(1, 0.1, width)
        weights[f"model.{side}.layer_norm.bias"] = rng.normal(0, 0.1, width)
    weights["lm_head.weight"] = weights["model.shared.weight"]
    weights["final_logits_bias"] = rng.normal(0, 0.1, (1, config["vocab_size"]))
    return {name: np.asarray(value, np.float32) for name, value in weights.items()}


def test_fp16_graph_keeps_fp32_io_and_follows_fp32():
    """A tiny random model: fp16 engines keep every FP32 input and output and stay near fp32."""
    import tensorrt as trt
    import torch

    from families.pegasus.model import compile_engine

    config = validate_config({
        "model_type": "pegasus", "d_model": 64, "vocab_size": 48, "encoder_layers": 1,
        "decoder_layers": 1, "encoder_attention_heads": 4, "decoder_attention_heads": 4,
        "encoder_ffn_dim": 128, "decoder_ffn_dim": 128, "max_position_embeddings": 16,
        "activation_function": "relu", "scale_embedding": True})
    weights, length = _tiny_weights(config), 8
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    outputs = {}
    for precision in ("fp32", "fp16"):
        engines = [runtime.deserialize_cuda_engine(compile_engine(
            config, weights, length, decoder=decoder, precision=precision)) for decoder in (False, True)]
        io = []
        for engine in engines:
            tensors = {}
            for index in range(engine.num_io_tensors):
                name = engine.get_tensor_name(index)
                dtype = engine.get_tensor_dtype(name)
                assert dtype in (trt.float32, trt.int32), (precision, name, dtype)
                tensors[name] = torch.zeros(tuple(engine.get_tensor_shape(name)), device="cuda",
                                            dtype=torch.float32 if dtype == trt.float32 else torch.int32)
            io.append(tensors)
        encoder, decoder = io
        encoder["input_ids"].copy_(torch.tensor([5, 9, 3, 7, 1, 0, 0, 0]))
        encoder["attention_mask"].copy_(torch.tensor([0.0] * 5 + [-1e9] * 3))
        for engine, tensors in zip(engines, io):
            context = engine.create_execution_context()
            if tensors is decoder:
                decoder["encoder_output"].copy_(encoder["encoder_output"])
                decoder["attention_mask"].copy_(encoder["attention_mask"])
            for name, tensor in tensors.items():
                context.set_tensor_address(name, tensor.data_ptr())
            context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
        outputs[precision] = (encoder["encoder_output"][:5].clone(), decoder["logits"].clone(),
                              decoder["present_k_0"].clone())
    # fp16 errors scale with each output's range (logits reach about 40 here, where the fp16 step
    # is 0.03), so compare against 1% of the largest reference value; fp16 stays below 0.25%.
    for reference, actual in zip(outputs["fp32"], outputs["fp16"]):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, reference, rtol=0, atol=0.01 * reference.abs().max().item())
