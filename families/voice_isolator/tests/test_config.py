# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from families.voice_isolator.config import OFFLINE_CONFIG, band_edges, validate_config
from tensorrt_model_connect.build import BuildRequest


def test_published_offline_geometry():
    config = validate_config(deepcopy(OFFLINE_CONFIG))
    edges = band_edges(config)
    assert config["width"] == 512
    assert len(edges) == 46
    assert edges[0] == (0, 4) and edges[-1] == (1024, 1025)
    assert [b for _, b in edges[:-1]] == [a for a, _ in edges[1:]]


@pytest.mark.parametrize(
    "field,value",
    [
        ("width", 320),
        ("causal", True),
        ("causal", 0),
        ("sample_rate", 16000),
        ("n_fft", 2048.0),
        ("offline_passes", 2),
        ("unknown_option", True),
    ],
)
def test_reject_unimplemented_topologies(field, value):
    raw = deepcopy(OFFLINE_CONFIG)
    raw[field] = value
    with pytest.raises(ValueError, match="offline checkpoint configuration"):
        validate_config(raw)


def test_missing_configuration_is_not_a_default():
    raw = deepcopy(OFFLINE_CONFIG)
    del raw["width"]
    with pytest.raises(ValueError, match="offline checkpoint configuration"):
        validate_config(raw)


@pytest.mark.parametrize(
    "option,value",
    [
        ("precision", "bf16"),
        ("backend", "trt_rtx"),
        ("task", "audio_generation"),
        ("max_batch_size", 2),
        ("tensor_parallel_size", 2),
        ("context_parallel_size", 2),
        ("quantization", "fp8"),
        ("fp32_layers", (0,)),
        ("dynamic_kv_cache", True),
        ("mtp_seq_len", 2),
        ("max_sequence_length", 128),
        ("image_height", 224),
        ("image_width", 224),
        ("video_num_frames", 1),
    ],
)
def test_build_options_are_explicitly_rejected(option, value):
    from families.voice_isolator.model import build

    request = BuildRequest(
        Path("model"), Path("output.bundle"), "voice_isolator", "speech_to_speech", "fp32"
    )
    error = NotImplementedError if option == "dynamic_kv_cache" else ValueError
    with pytest.raises(error, match="voice_isolator"):
        build(replace(request, **{option: value}), None)


def test_default_request_reaches_checkpoint_loading():
    from families.voice_isolator.model import build

    request = BuildRequest(
        Path("model"), Path("output.bundle"), "voice_isolator", "speech_to_speech", "fp32"
    )
    with pytest.raises(FileNotFoundError):
        build(request, None)
