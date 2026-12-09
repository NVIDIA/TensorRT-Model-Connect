# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from tensorrt_model_connect import BuildRequest
from families.minicpm3.model import geometry
from families.minicpm3.model import build


def config():
    return {"model_type": "minicpm3", "hidden_size": 2560, "num_attention_heads": 40,
        "num_key_value_heads": 40, "num_hidden_layers": 62, "intermediate_size": 6400,
        "vocab_size": 73448, "max_position_embeddings": 32768, "q_lora_rank": 768,
        "kv_lora_rank": 256, "qk_nope_head_dim": 64, "qk_rope_head_dim": 32,
        "rope_scaling": {"type": "longrope", "short_factor": [1.0] * 16,
                         "long_factor": [2.0] * 16, "original_max_position_embeddings": 32768},
        "scale_emb": 12, "scale_depth": 1.4, "dim_model_base": 256}


def test_latent_geometry_and_longrope_factors():
    value = config()
    assert geometry(value) == (3840, 2560)
    with pytest.raises(ValueError, match="short_factor"):
        geometry({**value, "rope_scaling": {**value["rope_scaling"], "short_factor": [1.0]}})
    with pytest.raises(ValueError, match="scale_emb"):
        geometry({**value, "scale_emb": 0})
    with pytest.raises(NotImplementedError, match="pretraining_tp"):
        geometry({**value, "pretraining_tp": 2})


def test_wrong_family_is_rejected():
    with pytest.raises(ValueError, match="model_type"):
        geometry({**config(), "model_type": "minicpm"})


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "minicpm3", "text_continuation", "fp32")
    for update in ({"precision": "bf16"}, {"task": "encoding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
