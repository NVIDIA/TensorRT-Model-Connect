# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import numpy as np
from .checkpoint_mapper import WeightDict, _open_safetensors, _has_tensor, _load_tensor

_TEXT_PREFIXES = ("",)


def _first_existing(readers, suffix: str) -> str:
    for prefix in _TEXT_PREFIXES:
        candidate = f"{prefix}{suffix}"
        if _has_tensor(readers, candidate):
            return candidate
    raise KeyError(f"Missing SAM3 tensor {suffix!r} under known prefixes")


def _transpose(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr.T, dtype=np.float32)


def _load_optional(readers, suffix: str) -> np.ndarray | None:
    try:
        return _load_tensor(readers, _first_existing(readers, suffix)).astype(np.float32)
    except KeyError:
        return None


def _load_sam3_vision_weights(model_dir: str, cfg: dict) -> WeightDict:
    readers = _open_safetensors(Path(model_dir))
    weights = WeightDict()

    def load(suffix: str) -> np.ndarray:
        return _load_tensor(readers, _first_existing(readers, suffix)).astype(np.float32)

    def load_linear(suffix: str) -> np.ndarray:
        return _transpose(load(suffix))

    weights["vision.patch_embed.weight"] = load(
        "vision_encoder.backbone.embeddings.patch_embeddings.projection.weight"
    )
    bias = _load_optional(
        readers, "vision_encoder.backbone.embeddings.patch_embeddings.projection.bias"
    )
    if bias is not None:
        weights["vision.patch_embed.bias"] = bias
    weights["vision.position_embeddings"] = load(
        "vision_encoder.backbone.embeddings.position_embeddings"
    )
    weights["vision.pre_layer_norm.weight"] = load("vision_encoder.backbone.layer_norm.weight")
    weights["vision.pre_layer_norm.bias"] = load("vision_encoder.backbone.layer_norm.bias")
    for layer_idx in range(cfg["vision_num_layers"]):
        src = f"vision_encoder.backbone.layers.{layer_idx}"
        dst = f"vision.layers.{layer_idx}"
        for norm in ("layer_norm1", "layer_norm2"):
            weights[f"{dst}.{norm}.weight"] = load(f"{src}.{norm}.weight")
            weights[f"{dst}.{norm}.bias"] = load(f"{src}.{norm}.bias")
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            weights[f"{dst}.attention.{proj}.weight"] = load_linear(
                f"{src}.attention.{proj}.weight"
            )
            weights[f"{dst}.attention.{proj}.bias"] = load(f"{src}.attention.{proj}.bias")
        weights[f"{dst}.mlp.fc1.weight"] = load_linear(f"{src}.mlp.fc1.weight")
        weights[f"{dst}.mlp.fc1.bias"] = load(f"{src}.mlp.fc1.bias")
        weights[f"{dst}.mlp.fc2.weight"] = load_linear(f"{src}.mlp.fc2.weight")
        weights[f"{dst}.mlp.fc2.bias"] = load(f"{src}.mlp.fc2.bias")
    for level in range(3):
        src = f"vision_encoder.neck.fpn_layers.{level}"
        dst = f"vision.fpn.{level}"
        if level == 0:
            weights[f"{dst}.deconv0.weight"] = load(f"{src}.scale_layers.0.weight")
            weights[f"{dst}.deconv0.bias"] = load(f"{src}.scale_layers.0.bias")
            weights[f"{dst}.deconv1.weight"] = load(f"{src}.scale_layers.2.weight")
            weights[f"{dst}.deconv1.bias"] = load(f"{src}.scale_layers.2.bias")
        elif level == 1:
            weights[f"{dst}.deconv0.weight"] = load(f"{src}.scale_layers.0.weight")
            weights[f"{dst}.deconv0.bias"] = load(f"{src}.scale_layers.0.bias")
        weights[f"{dst}.proj1.weight"] = load(f"{src}.proj1.weight")
        weights[f"{dst}.proj1.bias"] = load(f"{src}.proj1.bias")
        weights[f"{dst}.proj2.weight"] = load(f"{src}.proj2.weight")
        weights[f"{dst}.proj2.bias"] = load(f"{src}.proj2.bias")
    return weights


def _load_sam3_core_weights(model_dir: str, cfg: dict) -> WeightDict:
    readers = _open_safetensors(Path(model_dir))
    weights = WeightDict()

    def load(suffix: str) -> np.ndarray:
        return _load_tensor(readers, _first_existing(readers, suffix)).astype(np.float32)

    def load_linear(dst: str, suffix: str) -> None:
        weights[f"{dst}.weight"] = _transpose(load(f"{suffix}.weight"))
        weights[f"{dst}.bias"] = load(f"{suffix}.bias")

    def load_norm(dst: str, suffix: str) -> None:
        weights[f"{dst}.weight"] = load(f"{suffix}.weight")
        weights[f"{dst}.bias"] = load(f"{suffix}.bias")

    def load_attention(dst: str, suffix: str) -> None:
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            load_linear(f"{dst}.{proj}", f"{suffix}.{proj}")

    def load_sam3_mlp(dst: str, suffix: str) -> None:
        load_linear(f"{dst}.fc1", f"{suffix}.fc1")
        load_linear(f"{dst}.fc2", f"{suffix}.fc2")

    def load_decoder_mlp(dst: str, suffix: str, num_layers: int) -> None:
        for layer_idx in range(1, num_layers + 1):
            load_linear(f"{dst}.layer{layer_idx}", f"{suffix}.layer{layer_idx}")

    weights["geometry_encoder.cls_embed.weight"] = load("geometry_encoder.cls_embed.weight")
    load_linear("geometry_encoder.final_proj", "geometry_encoder.final_proj")
    load_norm("geometry_encoder.prompt_layer_norm", "geometry_encoder.prompt_layer_norm")
    for layer_idx in range(cfg["geometry_encoder_layers"]):
        src = f"geometry_encoder.layers.{layer_idx}"
        dst = f"geometry_encoder.layers.{layer_idx}"
        for norm in ("layer_norm1", "layer_norm2", "layer_norm3"):
            load_norm(f"{dst}.{norm}", f"{src}.{norm}")
        load_attention(f"{dst}.self_attn", f"{src}.self_attn")
        load_attention(f"{dst}.cross_attn", f"{src}.cross_attn")
        load_sam3_mlp(f"{dst}.mlp", f"{src}.mlp")
    load_norm("geometry_encoder.output_layer_norm", "geometry_encoder.output_layer_norm")
    for layer_idx in range(cfg["detr_encoder_layers"]):
        src = f"detr_encoder.layers.{layer_idx}"
        dst = f"detr_encoder.layers.{layer_idx}"
        for norm in ("layer_norm1", "layer_norm2", "layer_norm3"):
            load_norm(f"{dst}.{norm}", f"{src}.{norm}")
        load_attention(f"{dst}.self_attn", f"{src}.self_attn")
        load_attention(f"{dst}.cross_attn", f"{src}.cross_attn")
        load_sam3_mlp(f"{dst}.mlp", f"{src}.mlp")
    for layer_idx in range(cfg["detr_decoder_layers"]):
        src = f"detr_decoder.layers.{layer_idx}"
        dst = f"detr_decoder.layers.{layer_idx}"
        for norm in (
            "self_attn_layer_norm",
            "text_cross_attn_layer_norm",
            "vision_cross_attn_layer_norm",
            "mlp_layer_norm",
        ):
            load_norm(f"{dst}.{norm}", f"{src}.{norm}")
        load_attention(f"{dst}.self_attn", f"{src}.self_attn")
        load_attention(f"{dst}.text_cross_attn", f"{src}.text_cross_attn")
        load_attention(f"{dst}.vision_cross_attn", f"{src}.vision_cross_attn")
        load_sam3_mlp(f"{dst}.mlp", f"{src}.mlp")
    load_norm("detr_decoder.output_layer_norm", "detr_decoder.output_layer_norm")
    weights["query_embed.weight"] = load("detr_decoder.query_embed.weight")
    weights["reference_points.weight"] = load("detr_decoder.reference_points.weight")
    weights["presence_token.weight"] = load("detr_decoder.presence_token.weight")
    load_decoder_mlp("box_head", "detr_decoder.box_head", 3)
    load_decoder_mlp("presence_head", "detr_decoder.presence_head", 3)
    load_norm("presence_layer_norm", "detr_decoder.presence_layer_norm")
    load_decoder_mlp("ref_point_head", "detr_decoder.ref_point_head", 2)
    load_decoder_mlp("box_rpb_embed_x", "detr_decoder.box_rpb_embed_x", 2)
    load_decoder_mlp("box_rpb_embed_y", "detr_decoder.box_rpb_embed_y", 2)
    load_decoder_mlp("dot_product_scoring.text_mlp", "dot_product_scoring.text_mlp", 2)
    load_norm("dot_product_scoring.text_mlp_out_norm", "dot_product_scoring.text_mlp_out_norm")
    load_linear("dot_product_scoring.text_proj", "dot_product_scoring.text_proj")
    load_linear("dot_product_scoring.query_proj", "dot_product_scoring.query_proj")
    for layer_idx in range(2):
        src = f"mask_decoder.pixel_decoder.conv_layers.{layer_idx}"
        dst = f"mask_decoder.pixel_decoder.conv_layers.{layer_idx}"
        weights[f"{dst}.weight"] = load(f"{src}.weight")
        weights[f"{dst}.bias"] = load(f"{src}.bias")
        load_norm(
            f"mask_decoder.pixel_decoder.norms.{layer_idx}",
            f"mask_decoder.pixel_decoder.norms.{layer_idx}",
        )
    for layer_idx in range(3):
        load_linear(
            f"mask_decoder.mask_embedder.layers.{layer_idx}",
            f"mask_decoder.mask_embedder.layers.{layer_idx}",
        )
    weights["mask_decoder.instance_projection.weight"] = load(
        "mask_decoder.instance_projection.weight"
    )
    weights["mask_decoder.instance_projection.bias"] = load("mask_decoder.instance_projection.bias")
    load_attention("mask_decoder.prompt_cross_attn", "mask_decoder.prompt_cross_attn")
    load_norm("mask_decoder.prompt_cross_attn_norm", "mask_decoder.prompt_cross_attn_norm")
    return weights
