# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from tensorrt_model_connect import BuildRequest
from families.hyperclovax.model import build, geometry, load_weights


def _config():
    from transformers import HyperCLOVAXConfig
    return HyperCLOVAXConfig(hidden_size=32, intermediate_size=48, num_hidden_layers=1, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, vocab_size=64, max_position_embeddings=16, use_post_norm=True, bos_token_id=1, eos_token_id=2, pad_token_id=0).to_dict()


def test_post_normalized_projection_geometry():
    config = _config()
    assert geometry(config) == (32, 16)
    with pytest.raises(NotImplementedError, match="post-normalized"):
        geometry({**config, "use_post_norm": False})
    with pytest.raises(ValueError, match="finite"):
        geometry({**config, "attention_multiplier": float("nan")})


def test_sharded_checkpoint_requires_post_norm_weights(tmp_path):
    from safetensors.torch import save_file
    from transformers import HyperCLOVAXConfig, HyperCLOVAXForCausalLM

    config = HyperCLOVAXConfig(**_config())
    weights = dict(HyperCLOVAXForCausalLM(config).state_dict())
    index = {}
    for part in range(2):
        name = f"model-{part}.safetensors"
        selected = {key: value for offset, (key, value) in enumerate(weights.items()) if offset % 2 == part}
        index.update({key: name for key in selected})
        save_file(selected, tmp_path / name)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    loaded = load_weights(tmp_path, config.to_dict())
    assert loaded.keys() == weights.keys()
    del index["model.layers.0.post_norm1.weight"]
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    with pytest.raises(ValueError, match="post_norm1.weight"):
        load_weights(tmp_path, config.to_dict())


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "hyperclovax", "text_continuation", "fp32")
    for update in ({"precision": "bf16"}, {"task": "embedding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
