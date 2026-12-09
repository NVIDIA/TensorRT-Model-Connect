# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest
from families.bros.model import Graph, build, validate_config


def test_profile_rejections(tmp_path):
    with pytest.raises(ValueError, match="FP32"):
        build(
            BuildRequest(tmp_path, tmp_path / "test.bundle", "bros", "document_tokens_to_token_and_pooled_features", "fp16"),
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
