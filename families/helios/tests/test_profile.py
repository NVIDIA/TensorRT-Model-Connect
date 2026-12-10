# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from tensorrt_model_connect.build import BuildRequest

from families.helios.model import _validate_scheduler, build
from families.helios.profile import Profile


def request(**kwargs):
    request_defaults = {
        "model_dir": Path("model"),
        "output_path": Path("helios.bundle"),
        "family": "helios",
        "task": "video_text_to_future_video",
        "precision": "bf16",
    }
    return BuildRequest(**(request_defaults | kwargs))


def test_checkpoint_profile_matches_reference_geometry():
    profile = Profile()
    assert profile.pixel_shape == (1, 3, 33, 384, 640)
    assert profile.latent_shape == (1, 16, 9, 48, 80)
    assert profile.text_length == 512


@pytest.mark.parametrize(
    "options",
    [
        {"precision": "fp16"},
        {"quantization": "fp8"},
        {"tensor_parallel_size": 2},
        {"task": "video_text_to_video_edit"},
        {"context_parallel_size": 2},
        {"image_width": 642},
        {"video_num_frames": 34},
        {"max_sequence_length": 513},
    ],
)
def test_unsupported_build_options_fail_before_loading_weights(options):
    with pytest.raises(ValueError, match="Helios"):
        build(request(**options), None)


def test_dynamic_kv_cache_is_rejected_before_loading_weights():
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(request(dynamic_kv_cache=True), None)


@pytest.mark.parametrize("changed", [{"stages": True}, {"predict_x0": 1}, {"base_shift": 0.8}])
def test_scheduler_rejects_incompatible_shape_shift_or_type(tmp_path, changed):
    settings = {
        "_class_name": "HeliosScheduler",
        "disable_corrector": [],
        "lower_order_final": True,
        "num_train_timesteps": 1000,
        "predict_x0": True,
        "prediction_type": "flow_prediction",
        "scheduler_type": "unipc",
        "shift": 1.0,
        "solver_order": 2,
        "solver_p": None,
        "solver_type": "bh2",
        "stages": 1,
        "thresholding": False,
        "time_shift_type": "exponential",
        "use_dynamic_shifting": True,
        "use_flow_sigmas": True,
    }
    folder = tmp_path / "scheduler"
    folder.mkdir()
    config = folder / "scheduler_config.json"
    config.write_text(json.dumps(settings), encoding="utf-8")
    _validate_scheduler(tmp_path)
    config.write_text(json.dumps(settings | changed), encoding="utf-8")
    with pytest.raises(ValueError, match=next(iter(changed))):
        _validate_scheduler(tmp_path)
