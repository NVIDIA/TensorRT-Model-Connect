# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.ernie4_5_vl_moe.config import CheckpointConfig, VisionConfig
from families.ernie4_5_vl_moe.tests.reference import reference_config


def checkpoint():
    return {
        "architectures": ["Ernie4_5_VLMoeForConditionalGeneration"],
        "model_type": "ernie4_5_moe_vl",
        "hidden_size": 2560,
        "num_hidden_layers": 28,
        "num_attention_heads": 20,
        "num_key_value_heads": 4,
        "vocab_size": 103424,
        "torch_dtype": "bfloat16",
        "intermediate_size": 12288,
        "hidden_act": "silu",
        "rope_3d": True,
        "rope_theta": 500000,
        "rope_scaling": {"type": "default", "mrope_section": [22, 22, 20]},
        "max_position_embeddings": 131072,
        "rms_norm_eps": 1e-5,
        "moe_intermediate_size": [1536, 512],
        "moe_num_experts": [64, 64],
        "moe_k": 6,
        "moe_num_shared_experts": 2,
        "moe_layer_start_index": [1, 1],
        "moe_layer_end_index": [29, 28],
        "moe_layer_interval": 1,
        "moe_gate": "topk",
        "moe_use_aux_free": True,
        "use_bias": False,
        "use_rmsnorm": True,
        "use_cache": True,
        "tie_word_embeddings": True,
        "spatial_conv_size": 2,
        "temporal_conv_size": 2,
        "pixel_hidden_size": 1280,
        "im_patch_id": 100295,
        "image_start_token_id": 101304,
        "image_end_token_id": 101305,
        "video_start_token_id": 101306,
        "video_end_token_id": 101307,
        "eos_token_id": 2,
        "bos_token_id": 1,
        "pad_token_id": 0,
        "vision_config": {
            "depth": 32,
            "hidden_size": 1280,
            "in_channels": 3,
            "mlp_ratio": 4,
            "num_heads": 16,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "hidden_act": "quick_gelu",
            "attn_sep": True,
        },
    }


def test_original_checkpoint_geometry():
    config = CheckpointConfig.from_document(checkpoint())

    assert config.vision == VisionConfig(depth=32, width=1280, heads=16, patch_side=14)
    assert config.text.head_dim == 128
    assert config.text.expert_widths == (1536, 512)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rope_3d", 1),
        ("model_type", "ernie4_5_moe"),
        ("moe_intermediate_size", [512, 1536]),
        ("rope_scaling", {"type": "default", "mrope_section": [20, 22, 22]}),
        ("num_attention_heads", 32),
        ("image_start_token_id", 2),
    ],
)
def test_reject_incompatible_checkpoint(field, value):
    document = checkpoint()
    document[field] = value
    with pytest.raises(ValueError, match=field):
        CheckpointConfig.from_document(document)


def test_reject_nonsplit_vision_attention():
    document = checkpoint()
    document["vision_config"]["attn_sep"] = False
    with pytest.raises(ValueError, match="attn_sep"):
        CheckpointConfig.from_document(document)


def test_reference_selects_upstream_weight_converters(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(checkpoint()))
    config = reference_config(tmp_path)
    assert config.model_type == "ernie4_5_vl_moe"
    assert config.text_config.moe_num_experts == 64
    assert config.text_config.moe_intermediate_size == [1536, 512]
