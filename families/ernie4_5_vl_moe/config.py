# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the original ERNIE-4.5-VL-28B-A3B-Thinking checkpoint."""

from dataclasses import dataclass


ARCHITECTURE = "Ernie4_5_VLMoeForConditionalGeneration"
MODEL_TYPE = "ernie4_5_moe_vl"


def _require(document, expected):
    if not isinstance(document, dict):
        raise ValueError("Expected an ERNIE VL configuration object")
    for name, value in expected.items():
        actual = document.get(name)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"Unsupported ERNIE VL {name}: expected {value!r}")
        if isinstance(value, dict):
            _require(actual, value)
        elif isinstance(value, list) and any(
            type(item) is not type(expected_item)
            for item, expected_item in zip(actual, value, strict=True)
        ):
            raise ValueError(f"Unsupported ERNIE VL {name}: expected {value!r}")


@dataclass(frozen=True)
class VisionConfig:
    depth: int = 32
    width: int = 1280
    heads: int = 16
    patch_side: int = 14

    @property
    def patch_values(self) -> int:
        return 3 * self.patch_side**2


@dataclass(frozen=True)
class TextConfig:
    width: int = 2560
    layers: int = 28
    heads: int = 20
    kv_heads: int = 4
    head_dim: int = 128
    vocab_size: int = 103424
    dense_width: int = 12288
    expert_widths: tuple[int, int] = (1536, 512)
    experts_per_bank: int = 64
    top_k: int = 6
    shared_experts: int = 2
    max_positions: int = 131072
    rope_theta: int = 500000
    norm_eps: float = 1e-5


@dataclass(frozen=True)
class CheckpointConfig:
    text: TextConfig
    vision: VisionConfig

    @classmethod
    def from_document(cls, document):
        text = TextConfig()
        vision = VisionConfig()
        _require(
            document,
            {
                "architectures": [ARCHITECTURE],
                "model_type": MODEL_TYPE,
                "torch_dtype": "bfloat16",
                "hidden_size": text.width,
                "num_hidden_layers": text.layers,
                "num_attention_heads": text.heads,
                "num_key_value_heads": text.kv_heads,
                "vocab_size": text.vocab_size,
                "intermediate_size": text.dense_width,
                "hidden_act": "silu",
                "rope_3d": True,
                "rope_theta": text.rope_theta,
                "rope_scaling": {"type": "default", "mrope_section": [22, 22, 20]},
                "max_position_embeddings": text.max_positions,
                "rms_norm_eps": text.norm_eps,
                "moe_intermediate_size": list(text.expert_widths),
                "moe_num_experts": [text.experts_per_bank] * 2,
                "moe_k": text.top_k,
                "moe_num_shared_experts": text.shared_experts,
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
                "pixel_hidden_size": vision.width,
                "im_patch_id": 100295,
                "image_start_token_id": 101304,
                "image_end_token_id": 101305,
                "video_start_token_id": 101306,
                "video_end_token_id": 101307,
                "eos_token_id": 2,
                "bos_token_id": 1,
                "pad_token_id": 0,
            },
        )
        _require(
            document.get("vision_config"),
            {
                "depth": vision.depth,
                "hidden_size": vision.width,
                "in_channels": 3,
                "mlp_ratio": 4,
                "num_heads": vision.heads,
                "patch_size": vision.patch_side,
                "spatial_merge_size": 2,
                "hidden_act": "quick_gelu",
                "attn_sep": True,
            },
        )
        return cls(text, vision)
