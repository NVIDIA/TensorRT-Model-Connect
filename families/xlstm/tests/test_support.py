# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from tensorrt_model_connect.build import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def checkpoint_config():
    return {
        "model_type": "xlstm",
        "architectures": ["xLSTMForCausalLM"],
        "embedding_dim": 4096,
        "head_dim": 512,
        "num_blocks": 32,
        "num_heads": 8,
        "vocab_size": 50304,
        "qk_dim_factor": 0.5,
        "v_dim_factor": 1.0,
        "ffn_proj_factor": 2.667,
        "ffn_round_up_to_multiple_of": 64,
        "norm_eps": 1e-6,
        "eps": 1e-6,
        "gate_soft_cap": 15.0,
        "output_logit_soft_cap": 30.0,
        "weight_mode": "single",
        "force_bos_token_insert": True,
        "bos_token_id": 0,
        "eos_token_id": 2,
    }


def test_owns_xlstm_checkpoint():
    family, support = resolve_family(ModelMetadata(config=checkpoint_config(), model_index={}))
    assert family == "xlstm"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "bf16"


def test_checkpoint_geometry():
    from families.xlstm.config import Config

    config = Config.from_hf(checkpoint_config())
    assert (config.layers, config.heads, config.query_head, config.value_head) == (32, 8, 256, 512)
    assert config.intermediate == 10944
    assert config.state_shapes == ((8, 256, 512), (8, 256, 1), (8, 1, 1))


@pytest.mark.parametrize(
    "change",
    [
        {"hidden_size": 3072},
        {"num_heads": 7},
        {"weight_mode": "fused"},
        {"norm_eps": float("nan")},
        {"gate_soft_cap": float("inf")},
        {"bos_token_id": -1},
        {"inference_state_dtype": "bfloat16"},
        {"tie_word_embeddings": True},
    ],
)
def test_rejects_unsupported_checkpoint_layout(change):
    from families.xlstm.config import Config

    with pytest.raises(ValueError):
        Config.from_hf(checkpoint_config() | change)


@pytest.mark.parametrize(
    "option",
    [
        {"precision": "fp16"},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"max_sequence_length": 1},
        {"dynamic_kv_cache": True},
        {"quantization": "fp8"},
        {"quantization": "nvfp4", "precision": "bf16"},
        {"quantization": "fp8", "precision": "fp16"},
        {"backend": "trt_rtx"},
        {"task": "text_generation"},
    ],
)
def test_build_rejects_unsupported_requests_before_reading_weights(tmp_path, option):
    from families.xlstm.model import build

    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "xlstm", "text_continuation", "fp32"
    )
    error = NotImplementedError if option.get("dynamic_kv_cache") else ValueError
    with pytest.raises(error, match="xlstm"):
        build(replace(request, **option), None)
