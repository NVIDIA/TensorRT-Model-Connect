# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the backbone checkpoint and its native-resolution processor."""

import json
import math
from pathlib import Path


def relative_position_index(grid):
    import numpy as np

    coords = np.indices((grid, grid)).reshape(2, -1)
    delta = coords[:, :, None] - coords[:, None, :]
    count = (2 * grid - 1) ** 2
    index = np.empty((grid * grid + 1, grid * grid + 1), dtype=np.int64)
    index[1:, 1:] = (delta[0] + grid - 1) * (2 * grid - 1) + delta[1] + grid - 1
    index[0, :] = count
    index[:, 0] = count + 1
    index[0, 0] = count + 2
    return index


def resolve(model_dir, weights):
    root = Path(model_dir)
    cfg = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if cfg.get("model_type") != "data2vec-vision" or cfg.get("architectures") != [
        "Data2VecVisionModel"
    ]:
        raise ValueError("data2vec_vision requires a Data2VecVisionModel backbone")
    if cfg.get("hidden_act", "gelu") != "gelu":
        raise NotImplementedError("data2vec_vision requires exact GELU")
    if cfg.get("use_mean_pooling", True):
        raise NotImplementedError("data2vec_vision requires the final token layer norm")
    size, patch = int(cfg["image_size"]), int(cfg["patch_size"])
    width, heads = int(cfg["hidden_size"]), int(cfg["num_attention_heads"])
    depth, inner = int(cfg["num_hidden_layers"]), int(cfg["intermediate_size"])
    eps = float(cfg["layer_norm_eps"])
    if min(size, patch, width, heads, depth, inner) < 1 or size % patch or width % heads:
        raise ValueError("data2vec_vision has invalid graph dimensions")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("data2vec_vision layer norm epsilon must be positive and finite")
    if int(cfg.get("num_channels", 3)) != 3:
        raise ValueError("data2vec_vision requires RGB images")
    processed_size = processor["size"]
    if isinstance(processed_size, dict):
        processed_size = (
            processed_size.get("height")
            if processed_size.get("height") == processed_size.get("width")
            else None
        )
    if processed_size != size or processor.get("do_center_crop", False):
        raise NotImplementedError("data2vec_vision requires native-resolution whole-image resize")
    if not processor.get("do_resize", True) or not processor.get("do_normalize", True):
        raise NotImplementedError("data2vec_vision requires resize and normalization")
    if processor.get("do_rescale", True) is not True or not math.isclose(
        processor.get("rescale_factor", 1 / 255), 1 / 255
    ):
        raise NotImplementedError("data2vec_vision requires pixels rescaled by 1/255")
    mean, std = processor["image_mean"], processor["image_std"]
    if (
        len(mean) != 3
        or len(std) != 3
        or not all(math.isfinite(v) for v in [*mean, *std])
        or min(std) <= 0
    ):
        raise ValueError("data2vec_vision requires three finite means and positive deviations")
    resample = int(processor["resample"])
    if resample not in (2, 3):
        raise NotImplementedError("data2vec_vision supports bilinear and bicubic resize")
    grid = size // patch

    def require(name, shape):
        if name not in weights or tuple(weights[name].shape) != shape:
            raise ValueError(
                f"data2vec_vision missing or incorrectly shaped tensor: {name}; expected {shape}"
            )

    require("embeddings.cls_token", (1, 1, width))
    require("embeddings.patch_embeddings.projection.weight", (width, 3, patch, patch))
    require("embeddings.patch_embeddings.projection.bias", (width,))
    require("layernorm.weight", (width,))
    require("layernorm.bias", (width,))
    if cfg.get("use_absolute_position_embeddings", False):
        require("embeddings.position_embeddings", (1, grid * grid + 1, width))
    bias_shape = ((2 * grid - 1) ** 2 + 3, heads)
    if cfg.get("use_shared_relative_position_bias", False):
        require("encoder.relative_position_bias.relative_position_bias_table", bias_shape)
    for index in range(depth):
        prefix = f"encoder.layer.{index}"
        for norm in ("layernorm_before", "layernorm_after"):
            for suffix in ("weight", "bias"):
                require(f"{prefix}.{norm}.{suffix}", (width,))
        for projection in ("query", "key", "value"):
            require(f"{prefix}.attention.attention.{projection}.weight", (width, width))
            if projection != "key":
                require(f"{prefix}.attention.attention.{projection}.bias", (width,))
        for projection, shape in (
            ("attention.output.dense", (width, width)),
            ("intermediate.dense", (inner, width)),
            ("output.dense", (width, inner)),
        ):
            require(f"{prefix}.{projection}.weight", shape)
            require(f"{prefix}.{projection}.bias", (shape[0],))
        if cfg.get("layer_scale_init_value", 0.1) > 0:
            require(f"{prefix}.lambda_1", (width,))
            require(f"{prefix}.lambda_2", (width,))
        if cfg.get("use_relative_position_bias", False):
            require(
                f"{prefix}.attention.attention.relative_position_bias.relative_position_bias_table",
                bias_shape,
            )
    observed = {int(key.split(".")[2]) for key in weights if key.startswith("encoder.layer.")}
    if observed != set(range(depth)):
        raise ValueError("data2vec_vision encoder depth disagrees with checkpoint")
    return dict(
        cfg,
        image_size=size,
        patch_size=patch,
        grid=grid,
        image_mean=mean,
        image_std=std,
        resample=resample,
    )
