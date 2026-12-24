# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from tensorrt_model_connect import BuildRequest
from families.xlm_roberta_xl.model import build, geometry, load_weights


def test_pre_normalized_checkpoint_geometry():
    config = {"model_type": "xlm-roberta-xl", "hidden_size": 2560, "num_attention_heads": 32,
              "num_hidden_layers": 36, "intermediate_size": 10240, "max_position_embeddings": 514,
              "vocab_size": 250880, "type_vocab_size": 1}
    assert geometry(config) == (32, 80)
    with pytest.raises(ValueError, match="model_type"):
        geometry({**config, "model_type": "xlm-roberta"})
    with pytest.raises(ValueError, match="divisible"):
        geometry({**config, "num_attention_heads": 31})
    with pytest.raises(NotImplementedError, match="bidirectional"):
        geometry({**config, "is_decoder": True})


def test_checkpoint_requires_final_encoder_norm(tmp_path):
    from safetensors.torch import save_file
    from transformers import XLMRobertaXLConfig, XLMRobertaXLModel

    config = XLMRobertaXLConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=1,
                               intermediate_size=32, max_position_embeddings=16, vocab_size=64)
    state = {"roberta." + key: tensor for key, tensor in XLMRobertaXLModel(config, add_pooling_layer=False).state_dict().items()}
    del state["roberta.encoder.LayerNorm.weight"]
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="encoder.LayerNorm.weight"):
        load_weights(tmp_path, config.to_dict())


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "xlm_roberta_xl", "encoding", "fp32")
    for update in ({"precision": "bf16"}, {"task": "embedding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "nvfp4"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
