# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Published pipeline ownership and explicit build-profile rejection."""

import json
from dataclasses import replace

import pytest
from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata, load_model_metadata, resolve_family
from families.audioldm2.support import describe


def test_published_pipeline_resolves(tmp_path):
    (tmp_path / "model_index.json").write_text(json.dumps(dict(_class_name="AudioLDM2Pipeline")))
    family, support = resolve_family(load_model_metadata(tmp_path))
    assert family == "audioldm2"
    assert support.default_task == "audio_diffusion_generation"
    assert support.default_precision == "fp16"
    assert {v.precision for v in support.variants} == {"fp16", "fp32"}


def test_other_pipelines_are_not_claimed():
    for name in ("AudioLDMPipeline", "MusicLDMPipeline", "StableAudioPipeline"):
        assert describe(ModelMetadata({}, dict(_class_name=name))) is None


def test_unsupported_builds_fail_before_reading_assets(tmp_path):
    from families.audioldm2.model import build

    request = BuildRequest(
        tmp_path, tmp_path / "audio.bundle", "audioldm2", "audio_diffusion_generation", "fp32"
    )
    cases = [
        dict(dynamic_kv_cache=True),
        dict(task="audio_generation"),
        dict(precision="bf16"),
        dict(backend="trt_rtx"),
        dict(max_batch_size=2),
        dict(tensor_parallel_size=2),
        dict(context_parallel_size=2),
        dict(quantization="fp8"),
        dict(fp32_layers=(0,)),
        dict(mtp_seq_len=2),
        dict(max_sequence_length=128),
        dict(image_height=64),
        dict(image_width=64),
        dict(video_num_frames=1),
    ]
    for changes in cases:
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **changes), None)


def test_component_precisions():
    from families.audioldm2.model import component_precision

    modes = ("clap", "t5", "projection", "language", "unet", "vae", "vocoder", "step")
    assert {m: component_precision(m, "fp32") for m in modes} == dict.fromkeys(modes, "fp32")
    assert {m: component_precision(m, "fp16") for m in modes} == dict(
        dict.fromkeys(modes, "fp16"), t5="bf16", step="fp32"
    )
