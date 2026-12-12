# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Inworld AI

import json

OFFLINE_CONFIG = {
    "band_plan": [[100, 1000], [250, 4000], [500, 8000], [1000, 16000], [2000, 24000]],
    "block_types": [
        "transformer",
        "mamba",
        "transformer",
        "mamba",
        "transformer",
        "mamba",
        "transformer",
    ],
    "causal": False,
    "chunk_seconds": 8.0,
    "correction_bound": 0.5,
    "dual_mode": False,
    "exclusive_axes": "time",
    "exclusive_self_attention": True,
    "hop_length": 480,
    "lookahead_frames": 0,
    "lookahead_frames_choices": [],
    "mamba_conv": 4,
    "mamba_expand": 2,
    "mamba_state": 16,
    "mode_film": False,
    "n_fft": 2048,
    "num_heads": 8,
    "overlap_seconds": 2.0,
    "sample_rate": 48000,
    "width": 512,
}


def validate_config(raw):
    if json.dumps(raw, sort_keys=True) != json.dumps(OFFLINE_CONFIG, sort_keys=True):
        raise ValueError("voice_isolator requires the published offline checkpoint configuration")
    return raw


def band_edges(config):
    bins = config["n_fft"] // 2 + 1
    hz_per_bin = config["sample_rate"] / config["n_fft"]
    start, edges = 0, []
    for width_hz, upto_hz in config["band_plan"]:
        width = max(1, round(width_hz / hz_per_bin))
        upto = min(bins, round(upto_hz / hz_per_bin))
        while start < upto:
            end = min(start + width, upto)
            edges.append((start, end))
            start = end
    if start < bins:
        edges.append((start, bins))
    return edges
