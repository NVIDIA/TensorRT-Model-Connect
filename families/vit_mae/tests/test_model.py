# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from tensorrt_model_connect import BuildRequest
from families.vit_mae.model import build, geometry, load_weights


def test_masked_patch_geometry():
    from transformers import ViTMAEConfig

    config = ViTMAEConfig().to_dict()
    assert geometry(config) == (196, 49)
    with pytest.raises(ValueError, match="mask ratio"):
        geometry({**config, "mask_ratio": 1.0})
    with pytest.raises(ValueError, match="divide"):
        geometry({**config, "patch_size": 15})


def test_checkpoint_requires_patch_projection(tmp_path):
    from safetensors.torch import save_file
    from transformers import ViTMAEConfig, ViTMAEModel

    config = ViTMAEConfig(hidden_size=32, num_attention_heads=4, num_hidden_layers=1, intermediate_size=48,
                         image_size=16, patch_size=4)
    weights = {"vit." + name: value for name, value in ViTMAEModel(config).state_dict().items()}
    del weights["vit.embeddings.patch_embeddings.projection.bias"]
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="projection.bias"):
        load_weights(tmp_path, config.to_dict())


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "vit_mae", "image_to_token_features", "fp32")
    for update in ({"precision": "bf16"}, {"task": "classification"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"},
                   {"max_sequence_length": 128}, {"image_height": 448}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)


@pytest.mark.parametrize("processor", [{"do_rescale": False}, {"rescale_factor": 0.5}])
def test_rejects_incompatible_rescaling_before_loading_weights(tmp_path, processor):
    from transformers import ViTMAEConfig

    ViTMAEConfig().save_pretrained(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "vit_mae", "image_to_token_features", "fp32")
    with pytest.raises(NotImplementedError, match="rescaling pixels"):
        build(request, None)
