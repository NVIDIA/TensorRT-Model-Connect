# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Original timm Conditional DETR safetensors layout."""

import numpy as np
from safetensors import safe_open

BACKBONE = "model.backbone.conv_encoder.model"
RESNET50 = ((3, 64, 256), (4, 128, 512), (6, 256, 1024), (3, 512, 2048))


def batch_norm_affine(gamma, beta, mean, variance):
    if np.any(variance < 0):
        raise ValueError("Conditional DETR batch normalization variance must be nonnegative")
    with np.errstate(over="ignore", invalid="ignore"):
        scale = gamma * (np.float32(1) / np.sqrt(variance + np.float32(1e-5)))
        shift = beta - mean * scale
    if not np.isfinite(scale).all() or not np.isfinite(shift).all():
        raise ValueError("Conditional DETR batch normalization exceeds the float32 range")
    return scale, shift


def tensor_shapes(config):
    shapes = {}
    hidden = config.hidden

    def vector_pair(name, width):
        shapes[f"{name}.weight"] = shapes[f"{name}.bias"] = (width,)

    def linear(name, src, dst):
        vector_pair(name, dst)
        shapes[f"{name}.weight"] = (dst, src)

    def conv(name, src, dst, kernel, norm=None):
        shapes[f"{name}.weight"] = (dst, src, kernel, kernel)
        if norm is None:
            shapes[f"{name}.bias"] = (dst,)
        else:
            vector_pair(norm, dst)
            shapes[f"{norm}.running_mean"] = shapes[f"{norm}.running_var"] = (dst,)

    conv(f"{BACKBONE}.conv1", 3, 64, 7, f"{BACKBONE}.bn1")
    channels = 64
    for stage, (length, width, output) in enumerate(RESNET50, start=1):
        for index in range(length):
            block = f"{BACKBONE}.layer{stage}.{index}"
            conv(f"{block}.conv1", channels, width, 1, f"{block}.bn1")
            conv(f"{block}.conv2", width, width, 3, f"{block}.bn2")
            conv(f"{block}.conv3", width, output, 1, f"{block}.bn3")
            if index == 0:
                conv(f"{block}.downsample.0", channels, output, 1, f"{block}.downsample.1")
            channels = output
    conv("model.input_projection", channels, hidden, 1)
    shapes["model.query_position_embeddings.weight"] = (config.num_queries, hidden)

    for index in range(config.encoder_layers):
        layer = f"model.encoder.layers.{index}"
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            linear(f"{layer}.self_attn.{name}", hidden, hidden)
        for name in ("self_attn_layer_norm", "final_layer_norm"):
            vector_pair(f"{layer}.{name}", hidden)
        linear(f"{layer}.fc1", hidden, config.encoder_ffn)
        linear(f"{layer}.fc2", config.encoder_ffn, hidden)
    for index in range(config.decoder_layers):
        layer = f"model.decoder.layers.{index}"
        for name in (
            "sa_qcontent_proj",
            "sa_qpos_proj",
            "sa_kcontent_proj",
            "sa_kpos_proj",
            "sa_v_proj",
            "ca_qcontent_proj",
            "ca_kcontent_proj",
            "ca_kpos_proj",
            "ca_qpos_sine_proj",
            "ca_v_proj",
            "self_attn.out_proj",
            "encoder_attn.out_proj",
        ):
            linear(f"{layer}.{name}", hidden, hidden)
        if index == 0:
            linear(f"{layer}.ca_qpos_proj", hidden, hidden)
        for name in ("self_attn_layer_norm", "encoder_attn_layer_norm", "final_layer_norm"):
            vector_pair(f"{layer}.{name}", hidden)
        linear(f"{layer}.fc1", hidden, config.decoder_ffn)
        linear(f"{layer}.fc2", config.decoder_ffn, hidden)

    vector_pair("model.decoder.layernorm", hidden)
    for name in ("model.decoder.ref_point_head", "model.decoder.query_scale", "bbox_predictor"):
        linear(f"{name}.layers.0", hidden, hidden)
    linear("model.decoder.ref_point_head.layers.1", hidden, 2)
    linear("model.decoder.query_scale.layers.1", hidden, hidden)
    linear("bbox_predictor.layers.1", hidden, hidden)
    linear("bbox_predictor.layers.2", hidden, 4)
    linear("class_labels_classifier", hidden, config.num_classes)
    return shapes


def _read_archive(archive, expected):
    present = set(archive.keys())
    missing = expected.keys() - present
    extra = present - expected.keys()
    if missing or extra:
        raise ValueError(
            f"Conditional DETR checkpoint tensors differ: missing={sorted(missing)}, "
            f"unexpected={sorted(extra)}"
        )
    for name, shape in expected.items():
        tensor = archive.get_slice(name)
        if tensor.get_dtype() != "F32" or tuple(tensor.get_shape()) != shape:
            raise ValueError(f"Expected FP32 tensor {name} with shape {shape}")
    return {name: archive.get_tensor(name) for name in expected}


def load_weights(model_dir, config):
    with safe_open(model_dir / "model.safetensors", framework="np") as archive:
        return _read_archive(archive, tensor_shapes(config))
