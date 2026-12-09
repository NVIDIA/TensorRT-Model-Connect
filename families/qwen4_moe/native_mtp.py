# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native graphs and weights of the one-layer Qwen4 embedded MTP predictor."""

from dataclasses import replace

import numpy as np
import tensorrt as trt

from .decoder import _build_and_write_plan, write_layer_plan
from .moe import routed_expert, write_layer_experts
from .residual import collapse_residual


class _PredictorWeights:
    """Bind the same family topology to mtp.layers, never base layer zero."""

    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.weight_dtype = checkpoint.weight_dtype

    @staticmethod
    def key(name):
        prefix = "model.language_model."
        if not name.startswith(prefix):
            raise ValueError(f"Unexpected Qwen4 predictor checkpoint key: {name}")
        return "mtp." + name[len(prefix):]

    def bf16(self, key, shape, *, fp32=False):
        return self.checkpoint.bf16(self.key(key), shape, fp32=fp32)

    def tensor(self, key, dtype, shape):
        return self.checkpoint.tensor(self.key(key), dtype, shape)


class _PredictorSections:
    def __init__(self, writer):
        self.writer = writer

    def open_section(self, name):
        return self.writer.open_section("mtp." + name)


def predictor_input(g, embedding, feedback, checkpoint, config):
    """Use either the last base residual bus or the previous draft residual bus."""
    def project(x, channels, name):
        if x.dtype != trt.float16 or tuple(x.shape)[1:] != (channels,):
            raise ValueError(f"Invalid Qwen4 MTP {name} geometry or dtype")
        gamma = checkpoint.bf16(f"mtp.pre_fc_norm_{name}.weight", (channels,), fp32=True)
        norm = g.rms_norm_zero_centered(x, gamma.reshape(1, channels), config.rms_norm_eps,
                                        out_dtype=trt.float16)
        # Unlike the FC, the hidden norm spans the entire residual bus, not one stream.
        width = config.hidden_size
        weights = checkpoint.bf16(f"mtp.fc_{name}.weight", (width, width))
        value = g.linear(g.reshape(norm, (-1, width)), weights, out_dtype=trt.float16, fp32_accum=True)
        return g.reshape(value, (-1, channels))

    token = project(embedding, config.hidden_size, "embedding")
    bus = project(feedback, config.hc_hidden_size, "hidden")
    return g.add(bus, g.concat([token] * config.hc_count, axis=1))


def write_predictor(checkpoint, writer, config, text_metadata, chunk, capacity, *, verbose=False):
    mtp = text_metadata.get("mtp", {})
    if (
        checkpoint.weight_dtype != np.float16
        or text_metadata.get("mtp_use_dedicated_embeddings") is not False
        or text_metadata.get("mtp_num_hidden_layers") != 1
        or not isinstance(mtp, dict)
        or mtp.get("num_hidden_layers") != 1
        or mtp.get("layer_types") != ["full_attention"]
        or mtp.get("mtp_use_hidden_state_from_layer") is not None
        or mtp.get("rope_theta") != config.rope_theta
    ):
        raise ValueError("Expected a single Qwen4 FP16 MTP layer with shared token embeddings")
    cfg = replace(config, num_hidden_layers=1, layer_types=("full_attention",), ple_layer_ids=())
    weights = _PredictorWeights(checkpoint)
    write_layer_plan(weights, writer, cfg, 0, chunk, capacity, "mtp.layer.0.plan", verbose=verbose)

    def project(g, rows):
        return {"hyper": predictor_input(g, rows("embedding", trt.float16, cfg.hidden_size),
                                         rows("feedback", trt.float16, cfg.hc_hidden_size),
                                         checkpoint, cfg)}

    def collapse(g, rows):
        return {"mixed": collapse_residual(g, rows("hyper", trt.float16, cfg.hc_hidden_size),
                                           weights, cfg)}

    def expert(g, rows):
        return {"result": routed_expert(g, rows("tokens", trt.float16, cfg.hidden_size), cfg)}

    for section, define in (("mtp.input", project), ("mtp.expert", expert), ("mtp.collapse", collapse)):
        _build_and_write_plan(writer, section + ".plan", chunk, define, dtype=trt.float16, verbose=verbose)
    # The checkpoint's predictor bank remains BF16 even when base experts are W4A4.
    write_layer_experts(weights, _PredictorSections(writer), 0, cfg)
