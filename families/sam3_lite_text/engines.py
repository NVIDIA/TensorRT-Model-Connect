# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Owned image-backbone and prompt-conditioned decoder composition."""

from .vision_encoder_builder import build_sam3_vision_encoder_engine
from .core_builder import build_sam3_core_engine
from .weights import _load_sam3_vision_weights, _load_sam3_core_weights


def compile_vision(root, c, verbose=False):
    v = c["vision_config"]
    b = v["backbone_config"]
    weights = _load_sam3_vision_weights(str(root), {"vision_num_layers": b["num_hidden_layers"]})
    return build_sam3_vision_encoder_engine(
        weights,
        image_size=b["image_size"],
        patch_size=b["patch_size"],
        pretrain_image_size=b["pretrain_image_size"],
        hidden_size=b["hidden_size"],
        intermediate_size=b["intermediate_size"],
        num_layers=b["num_hidden_layers"],
        num_heads=b["num_attention_heads"],
        window_size=b["window_size"],
        global_attn_indexes=b["global_attn_indexes"],
        fpn_hidden_size=v["fpn_hidden_size"],
        rope_theta=(b.get("rope_parameters") or {"rope_theta": b.get("rope_theta", 10000)})[
            "rope_theta"
        ],
        eps=b["layer_norm_eps"],
        precision="fp32",
        hidden_act=b["hidden_act"],
        verbose=verbose,
    )


def compile_core(root, c, verbose=False, text_length=32):
    v = c["vision_config"]
    encoder = c["detr_encoder_config"]
    decoder = c["detr_decoder_config"]
    geometry = c["geometry_encoder_config"]
    mask = c["mask_decoder_config"]
    weights = _load_sam3_core_weights(
        str(root),
        dict(
            detr_decoder_layers=decoder["num_layers"],
            detr_encoder_layers=encoder["num_layers"],
            geometry_encoder_layers=geometry["num_layers"],
        ),
    )
    return build_sam3_core_engine(
        weights,
        text_seq_len=text_length,
        hidden_size=decoder["hidden_size"],
        fpn_hidden_size=v["fpn_hidden_size"],
        fpn_shapes=tuple(tuple(x) for x in v["backbone_feature_sizes"]),
        num_queries=decoder["num_queries"],
        detr_encoder_layers=encoder["num_layers"],
        detr_encoder_heads=encoder["num_attention_heads"],
        detr_encoder_intermediate_size=encoder["intermediate_size"],
        detr_decoder_layers=decoder["num_layers"],
        detr_decoder_heads=decoder["num_attention_heads"],
        detr_decoder_intermediate_size=decoder["intermediate_size"],
        geometry_encoder_layers=geometry["num_layers"],
        geometry_encoder_heads=geometry["num_attention_heads"],
        geometry_encoder_intermediate_size=geometry["intermediate_size"],
        mask_num_heads=mask["num_attention_heads"],
        mask_num_upsampling_stages=mask["num_upsampling_stages"],
        layer_norm_eps=encoder["layer_norm_eps"],
        precision="fp32",
        encoder_hidden_act=encoder["hidden_act"],
        decoder_hidden_act=decoder["hidden_act"],
        geometry_encoder_hidden_act=geometry["hidden_act"],
        geometry_encoder_layer_norm_eps=geometry["layer_norm_eps"],
        verbose=verbose,
    )
