# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from tensorrt_model_connect import BuildRequest
from families.git.model import build, geometry, load_weights


def test_single_image_prefix_geometry():
    from transformers import GitConfig

    config = GitConfig().to_dict()
    assert geometry(config) == 197
    with pytest.raises(NotImplementedError, match="one image"):
        geometry({**config, "num_image_with_embedding": 6})
    with pytest.raises(NotImplementedError, match="QuickGELU"):
        geometry({**config, "vision_config": {**config["vision_config"], "hidden_act": "gelu"}})


def test_checkpoint_requires_visual_projection(tmp_path):
    from safetensors.torch import save_file
    from transformers import GitConfig, GitForCausalLM, GitVisionConfig

    vision = GitVisionConfig(hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                             num_attention_heads=2, image_size=8, patch_size=4)
    config = GitConfig(vision_config=vision.to_dict(), hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                       num_attention_heads=4, vocab_size=64, max_position_embeddings=16, tie_word_embeddings=False)
    weights = dict(GitForCausalLM(config).state_dict())
    del weights["git.visual_projection.visual_projection.0.weight"]
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="visual_projection.0.weight"):
        load_weights(tmp_path, config.to_dict())


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "git", "vision_language_generation", "fp32")
    for update in ({"precision": "bf16"}, {"task": "text_generation"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}, {"video_num_frames": 6}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
