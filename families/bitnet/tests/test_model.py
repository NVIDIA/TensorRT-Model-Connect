# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.bitnet.model import (FP8_CODE_STEP, Graph, build, compile_engine, geometry, required_shapes,
                                   unpack_ternary)


def _config():
    return {"model_type": "bitnet", "hidden_size": 2560, "intermediate_size": 6912, "num_attention_heads": 20,
            "num_key_value_heads": 5, "num_hidden_layers": 30, "vocab_size": 128256,
            "max_position_embeddings": 4096, "hidden_act": "relu2", "quantization_config": {
                "quant_method": "bitnet", "linear_class": "autobitlinear", "quantization_mode": "offline"}}


def test_packed_checkpoint_geometry():
    config = _config()
    assert geometry(config) == (128, 640)
    with pytest.raises(NotImplementedError, match="squared ReLU"):
        geometry({**config, "hidden_act": "silu"})
    with pytest.raises(NotImplementedError, match="offline"):
        geometry({**config, "quantization_config": {}})


def test_unpacking_matches_upstream_packer():
    import torch
    from transformers.integrations.bitnet import pack_weights

    original = torch.randint(-1, 2, (16, 12), generator=torch.Generator().manual_seed(2039)).float()
    packed = pack_weights(original.clone()).numpy()
    np.testing.assert_array_equal(unpack_ternary(packed, 16, 12), original.numpy())
    with pytest.raises(ValueError, match="ternary code"):
        unpack_ternary(np.full((4, 12), 255, dtype=np.uint8), 16, 12)
    with pytest.raises(ValueError, match="shape or dtype"):
        unpack_ternary(packed.astype(np.float32), 16, 12)


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "bitnet", "text_generation", "fp32")
    for update in ({"precision": "fp16"}, {"task": "embedding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)


def _tiny_checkpoint():
    import ml_dtypes

    config = {**_config(), "hidden_size": 64, "intermediate_size": 96, "num_attention_heads": 4,
              "num_key_value_heads": 2, "num_hidden_layers": 2, "vocab_size": 128, "max_position_embeddings": 16,
              "rms_norm_eps": 1e-5}
    random = np.random.default_rng(2041)
    weights = {}
    for name, shape in required_shapes(config).items():
        if name.endswith(".weight_scale"):
            weights[name] = np.array([0.03125], dtype=np.float32)
        elif name == "model.embed_tokens.weight":
            # The checkpoint stores the tied table in BF16.
            weights[name] = random.standard_normal(shape).astype(ml_dtypes.bfloat16).astype(np.float32)
        elif len(shape) == 2:
            weights[name] = random.integers(-1, 2, shape).astype(np.float32)
        else:
            weights[name] = (1 + 0.1 * random.standard_normal(shape)).astype(np.float32)
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    return config, weights


def _greedy_logits(plan, tokens):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    names = [engine.get_tensor_name(index) for index in range(engine.num_io_tensors)]
    tensors = {name: torch.zeros(tuple(engine.get_tensor_shape(name)), device="cuda",
                                 dtype=torch.int32 if name in ("input_ids", "position") else torch.float32)
               for name in names}
    caches = {name: tensors[name] for name in names if name.startswith("past_")}
    stream = torch.cuda.Stream()
    rows = []
    for position, token in enumerate(tokens):
        tensors["input_ids"].fill_(token)
        tensors["position"].fill_(position)
        for name in names:
            source = caches[name] if name.startswith("past_") else tensors[name]
            assert context.set_tensor_address(name, source.data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        rows.append(tensors["logits"].reshape(-1).clone())
        caches = {name: tensors["present_" + name.removeprefix("past_")].clone() for name in caches}
    return torch.stack(rows)


@pytest.mark.gpu
def test_bf16_decoder_matches_fp32_decoder():
    import torch

    config, weights = _tiny_checkpoint()
    tokens = [1, 5, 7, 9, 11, 13, 17, 19]
    reference = _greedy_logits(compile_engine(config, weights, 8), tokens)
    actual = _greedy_logits(compile_engine(config, weights, 8, precision="bf16"), tokens)
    assert torch.isfinite(actual).all()
    # Only the BF16 GEMM outputs and the language head input round.
    torch.testing.assert_close(actual, reference, atol=0.05 * reference.abs().max().item(), rtol=0)
    assert (actual.argmax(-1) == reference.argmax(-1)).float().mean() >= 0.75


def test_fp8_code_step_covers_the_integer_codes():
    assert -128 / FP8_CODE_STEP == -448
    config, weights = _tiny_checkpoint()
    with pytest.raises(ValueError, match="precision=bf16"):
        Graph(None, config, weights, 8, precision="fp32", quantization="fp8")


@pytest.mark.gpu
def test_fp8_decoder_runs_fp8_gemms_close_to_fp32_decoder():
    import tensorrt as trt
    import torch

    config, weights = _tiny_checkpoint()
    tokens = [1, 5, 7, 9, 11, 13, 17, 19]
    plan = compile_engine(config, weights, 8, precision="bf16", quantization="fp8")
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    layers = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert '"Datatype": "FP8"' in layers
    reference = _greedy_logits(compile_engine(config, weights, 8), tokens)
    actual = _greedy_logits(plan, tokens)
    assert torch.isfinite(actual).all()
    # Codes above 16 round to E4M3 on top of the BF16 rounding.
    torch.testing.assert_close(actual, reference, atol=0.1 * reference.abs().max().item(), rtol=0)
