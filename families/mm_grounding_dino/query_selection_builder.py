# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score and select the encoder proposals that seed the decoder."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from . import graph as g

_LAYER_NORM_EPS = 1e-5
_VALID_LOW = 0.01
_VALID_HIGH = 0.99


def encoder_proposals(shapes, dtype=np.float32):
    """Return ``(proposals, valid)`` for every encoder token.

    ``proposals`` is ``(1, tokens, 4)`` in inverse-sigmoid space with invalid
    entries set to ``+inf``; ``valid`` is the ``(1, tokens, 1)`` mask.
    """
    boxes = []
    for level, (height, width) in enumerate(shapes):
        grid_y, grid_x = np.meshgrid(
            np.arange(height, dtype=np.float64), np.arange(width, dtype=np.float64),
            indexing="ij")
        centre_x = (grid_x + 0.5) / width
        centre_y = (grid_y + 0.5) / height
        side = np.full_like(centre_x, 0.05 * (2.0 ** level))
        boxes.append(np.stack((centre_x, centre_y, side, side), axis=-1).reshape(-1, 4))
    raw = np.concatenate(boxes, axis=0)[None]

    valid = ((raw > _VALID_LOW) & (raw < _VALID_HIGH)).all(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        logits = np.log(raw / (1.0 - raw))
    logits = np.where(valid, logits, np.inf)
    return logits.astype(dtype), valid


def build_query_selection(network, vision, text, weights, config, shapes,
                          prefix="model", dtype=np.float32, text_mask=None):
    """Pick the decoder's reference points from the encoder's proposals.

    Returns ``(target, reference_points)``; ``target`` is the learned content
    query table and ``reference_points`` the gathered boxes after a sigmoid.
    """
    tokens = int(vision.shape[1])
    width = int(vision.shape[2])
    queries = config["num_queries"]

    proposals, valid = encoder_proposals(shapes, dtype)
    if proposals.shape[1] != tokens:
        raise ValueError("deformable proposal count does not match the token count")

    # Invalid positions contribute nothing to the query embedding.
    keep = g.add_constant(network, valid.shape, valid.astype(dtype), dtype)
    masked = network.add_elementwise(
        vision, keep, trt.ElementWiseOperation.PROD).get_output(0)
    query = g.add_linear(network, masked, weights[f"{prefix}.enc_output.weight"],
                         weights[f"{prefix}.enc_output.bias"], dtype=dtype)
    query = g.add_layer_norm(
        network, query, weights[f"{prefix}.enc_output_norm.weight"],
        weights[f"{prefix}.enc_output_norm.bias"], _LAYER_NORM_EPS, dtype=dtype)

    scores = build_contrastive_logits(
        network, query, text, config, weights[f"{prefix}.encoder_output_class_embed.bias"],
        text_mask=text_mask)

    # One score per token: the maximum over the padded text axis.
    best = network.add_reduce(
        scores, trt.ReduceOperation.MAX, 1 << 2, keep_dims=False).get_output(0)

    # The box each token proposes, in inverse-sigmoid space.
    delta = query
    for index in range(config["box_head_layers"]):
        delta = g.add_linear(
            network, delta,
            weights[f"{prefix}.encoder_output_bbox_embed.layers.{index}.weight"],
            weights[f"{prefix}.encoder_output_bbox_embed.layers.{index}.bias"], dtype=dtype)
        if index + 1 < config["box_head_layers"]:
            delta = g.add_relu(network, delta)
    grid = g.add_constant(network, proposals.shape, proposals, dtype)
    coords = network.add_elementwise(delta, grid, trt.ElementWiseOperation.SUM).get_output(0)

    # Top 900 tokens by score, then gather their boxes.
    topk = network.add_topk(best, trt.TopKOperation.MAX, queries, 1 << 1)
    indices = topk.get_output(1)
    gather = network.add_gather_v2(coords, indices, trt.GatherMode.DEFAULT)
    gather.axis = 1
    gather.num_elementwise_dims = 1
    reference = network.add_activation(
        gather.get_output(0), trt.ActivationType.SIGMOID).get_output(0)

    # The content queries are the learned table, not the gathered proposals.
    table = np.asarray(weights[f"{prefix}.query_position_embeddings.weight"],
                       dtype=dtype).reshape(1, queries, width)
    target = g.add_constant(network, table.shape, table, dtype)
    return target, reference


def build_contrastive_logits(network, hidden, text, config, bias, *, text_mask):
    """Scaled text similarity plus the learned scalar bias, computed in FP32."""
    hidden, _ = g._as_float32(network, hidden)
    text, _ = g._as_float32(network, text)
    scores = network.add_matrix_multiply(
        hidden, trt.MatrixOperation.NONE, text, trt.MatrixOperation.TRANSPOSE).get_output(0)
    scale = g.add_constant(network, (1, 1, 1), [1 / math.sqrt(int(hidden.shape[-1]))])
    scores = network.add_elementwise(scores, scale, trt.ElementWiseOperation.PROD).get_output(0)
    scores = g.add_sum(network, scores, g.add_constant(network, (1, 1, 1), bias))
    if text_mask is not None:
        mask, _ = g._as_float32(network, text_mask)
        masked = network.add_elementwise(
            mask, g.add_constant(network, (1, 1, 1), [0]), trt.ElementWiseOperation.LESS).get_output(0)
        negative_infinity = g.add_constant(network, (1, 1, 1), [-np.inf])
        scores = network.add_select(masked, negative_infinity, scores).get_output(0)

    pad_width = config["max_text_len"] - int(text.shape[1])
    if pad_width:
        shape = (1, int(hidden.shape[1]), pad_width)
        scores = g.concat(network, [scores, g.add_constant(network, shape, np.full(shape, -np.inf))], 2)
    return scores
