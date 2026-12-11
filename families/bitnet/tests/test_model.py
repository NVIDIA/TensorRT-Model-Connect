# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.bitnet.model import build, geometry, unpack_ternary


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
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "bitnet", "text_continuation", "fp32")
    for update in ({"precision": "bf16"}, {"task": "embedding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
