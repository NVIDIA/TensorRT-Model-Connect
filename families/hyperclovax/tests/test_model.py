# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.hyperclovax.model import BF16, PROJECTIONS, bf16_weights, build, geometry, load_weights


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


def test_bf16_build_keeps_projections_and_embedding_in_bf16(tmp_path):
    from safetensors.torch import save_file
    from transformers import HyperCLOVAXConfig, HyperCLOVAXForCausalLM

    config = HyperCLOVAXConfig(**_config())
    weights = dict(HyperCLOVAXForCausalLM(config).state_dict())
    save_file(weights, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "model.safetensors" for key in weights}}))
    names = bf16_weights(config.to_dict())
    assert names == {"model.embed_tokens.weight"} | {f"model.layers.0.{stem}.weight" for stem in PROJECTIONS}
    loaded = load_weights(tmp_path, config.to_dict(), names)
    for name, value in loaded.items():
        assert value.dtype == (BF16 if name in names else np.float32), name
    # The LM head and the norms keep FP32.
    assert loaded["lm_head.weight"].dtype == np.float32


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "hyperclovax", "text_generation", "fp32")
    for update in ({"precision": "fp16"}, {"task": "embedding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
