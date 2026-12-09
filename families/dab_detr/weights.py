# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Original timm DAB-DETR safetensors layout."""

import numpy as np
from safetensors import safe_open

BACKBONE = "model.backbone.conv_encoder.model._backbone"
RESNET50 = ((3, 64, 256), (4, 128, 512), (6, 256, 1024), (3, 512, 2048))


def batch_norm_affine(gamma, beta, mean, variance):
    if np.any(variance < 0):
        raise ValueError("DAB-DETR batch normalization variance must be nonnegative")
    with np.errstate(over="ignore", invalid="ignore"):
        scale = gamma * (np.float32(1) / np.sqrt(variance + np.float32(1e-5)))
        shift = beta - mean * scale
    if not np.isfinite(scale).all() or not np.isfinite(shift).all():
        raise ValueError("DAB-DETR batch normalization exceeds the float32 range")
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
    shapes["model.query_refpoint_embeddings.weight"] = (config.num_queries, 4)

    def ffn(prefix, expanded):
        linear(f"{prefix}.fc1", hidden, expanded)
        linear(f"{prefix}.fc2", expanded, hidden)
        vector_pair(f"{prefix}.final_layer_norm", hidden)
        shapes[f"{prefix}.activation_fn.weight"] = (1,)

    for index in range(config.encoder_layers):
        layer = f"model.encoder.layers.{index}"
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            linear(f"{layer}.self_attn.{name}", hidden, hidden)
        vector_pair(f"{layer}.self_attn_layer_norm", hidden)
        ffn(layer, config.encoder_ffn)

    for index in range(config.decoder_layers):
        layer = f"model.decoder.layers.{index}"
        self_attn = f"{layer}.self_attn"
        for name in ("query_content", "query_pos", "key_content", "key_pos", "value"):
            linear(f"{self_attn}.self_attn_{name}_proj", hidden, hidden)
        linear(f"{self_attn}.self_attn.output_proj", hidden, hidden)
        vector_pair(f"{self_attn}.self_attn_layer_norm", hidden)

        cross_attn = f"{layer}.cross_attn"
        for name in ("query_content", "query_pos_sine", "key_content", "key_pos", "value"):
            linear(f"{cross_attn}.cross_attn_{name}_proj", hidden, hidden)
        if index == 0:
            linear(f"{cross_attn}.cross_attn_query_pos_proj", hidden, hidden)
        linear(f"{cross_attn}.cross_attn.output_proj", hidden, hidden)
        vector_pair(f"{cross_attn}.cross_attn_layer_norm", hidden)
        ffn(f"{layer}.mlp", config.decoder_ffn)

    vector_pair("model.decoder.layernorm", hidden)
    for prefix, inputs, outputs in (
        ("model.encoder.query_scale", hidden, hidden),
        ("model.decoder.query_scale", hidden, hidden),
        ("model.decoder.ref_point_head", 2 * hidden, hidden),
        ("model.decoder.ref_anchor_head", hidden, 2),
    ):
        linear(f"{prefix}.layers.0", inputs, hidden)
        linear(f"{prefix}.layers.1", hidden, outputs)
    for index, output in enumerate((hidden, hidden, 4)):
        linear(f"model.decoder.bbox_embed.layers.{index}", hidden, output)
    linear("class_embed", hidden, config.num_classes)
    return shapes


def _read_archive(archive, expected):
    present = set(archive.keys())
    missing = expected.keys() - present
    extra = present - expected.keys()
    if missing or extra:
        raise ValueError(
            f"DAB-DETR checkpoint tensors differ: missing={sorted(missing)}, "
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
