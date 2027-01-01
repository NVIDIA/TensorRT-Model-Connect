# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest
from families.bros.model import Graph, build, validate_config


def test_profile_rejections(tmp_path):
    with pytest.raises(ValueError, match="fp16 or FP32"):
        build(
            BuildRequest(tmp_path, tmp_path / "test.bundle", "bros", "document_tokens_to_token_and_pooled_features", "bf16"),
            None,
        )
    with pytest.raises(NotImplementedError, match="quantization"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "test.bundle",
                "bros",
                "document_tokens_to_token_and_pooled_features",
                "fp16",
                quantization="int8",
            ),
            None,
        )
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "test.bundle",
                "bros",
                "document_tokens_to_token_and_pooled_features",
                "fp32",
                dynamic_kv_cache=True,
            ),
            None,
        )
    with pytest.raises(ValueError, match="128-token"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "test.bundle",
                "bros",
                "document_tokens_to_token_and_pooled_features",
                "fp32",
                max_sequence_length=512,
            ),
            None,
        )


def test_no_missing_or_unsupported_geometry():
    with pytest.raises(ValueError, match="missing checkpoint tensor"):
        Graph(None, {}, {}).weight("embeddings.word_embeddings.weight")
    with pytest.raises(ValueError, match=r"missing checkpoint tensor pooler\.dense\.bias"):
        Graph(None, {}, {"pooler.dense.weight": np.eye(2)}).linear(None, "pooler.dense")
    with pytest.raises(ValueError, match="eight coordinates"):
        validate_config(dict(model_type="bros", dim_bbox=4))


@pytest.mark.parametrize(
    ("field", "value"),
    [("hidden_size", 384), ("vocab_size", 127), ("type_vocab_size", 3), ("pad_token_id", 1)],
)
def test_rejects_checkpoint_geometry_that_runtime_cannot_load(tmp_path, field, value):
    from transformers import BrosConfig

    profile = dict(hidden_size=768, vocab_size=30522, type_vocab_size=2, pad_token_id=0)
    profile[field] = value
    BrosConfig(**profile).save_pretrained(tmp_path)
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "bros", "document_tokens_to_token_and_pooled_features", "fp32")
    with pytest.raises(ValueError, match="runtime requires"):
        build(request, None)


@pytest.mark.parametrize("key", ["attention_mask", "token_type_ids"])
def test_reference_optional_token_inputs(key):
    from families.bros.reference.adapter import _optional_token_inputs

    class RequestError(RuntimeError):
        pass

    assert dict(_optional_token_inputs({}, 2, RequestError)) == dict(_optional_token_inputs({key: []}, 2, RequestError)) == {}
    assert dict(_optional_token_inputs({key: [1, 0]}, 2, RequestError)) == {key: [1, 0]}
    for invalid in ([1], "", {}, None):
        with pytest.raises(RequestError, match=key):
            dict(_optional_token_inputs({key: invalid}, 2, RequestError))


def _tiny_engine_outputs(precision, mask_value):
    import torch
    import tensorrt as trt
    from transformers import BrosConfig, BrosModel
    from families.bros.model import compile_engine

    torch.manual_seed(5)
    config = BrosConfig(
        hidden_size=64,
        num_attention_heads=4,
        intermediate_size=96,
        num_hidden_layers=2,
        vocab_size=127,
        max_position_embeddings=128,
    )
    model = BrosModel(config).eval()
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(
        compile_engine(config.to_dict(), weights, cap=8, precision=precision)
    )
    context = engine.create_execution_context()
    corners = torch.rand(1, 8, 4)
    bbox = torch.cat((torch.minimum(corners[..., :2], corners[..., 2:]), torch.maximum(corners[..., :2], corners[..., 2:])), -1)
    mask = torch.zeros(1, 1, 1, 8)
    mask[..., 5:] = float(mask_value)
    tensors = dict(
        input_ids=torch.randint(127, (1, 8), dtype=torch.int32),
        token_type_ids=torch.zeros(1, 8, dtype=torch.int32),
        bbox=bbox,
        attention_mask=mask,
        token_features=torch.empty(1, 8, 64),
        pooled_features=torch.empty(1, 64),
    )
    tensors = {name: value.cuda() for name, value in tensors.items()}
    for name, value in tensors.items():
        assert engine.get_tensor_dtype(name) == (trt.int32 if value.dtype == torch.int32 else trt.float32)
        assert context.set_tensor_address(name, value.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return tensors["token_features"][0, :5].cpu(), tensors["pooled_features"].cpu()


def test_fp16_engine_matches_fp32_with_runtime_padding():
    import torch

    # The runtime pads with -FLT_MAX mask values; the fp16 graph must keep them finite.
    expected = _tiny_engine_outputs("fp32", -np.finfo(np.float32).max)
    actual = _tiny_engine_outputs("fp16", -np.finfo(np.float32).max)
    for got, want in zip(actual, expected):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, want, atol=0.05, rtol=0.02)
