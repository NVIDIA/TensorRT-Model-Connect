# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.ace_step.model import (
    _CONDITION_CONFIG,
    _DIT_CONFIG,
    _SCHEDULER_CONFIG,
    _TEXT_CONFIG,
    _VAE_CONFIG,
    _validate_snapshot,
)
from families.ace_step.tests.test_support import FILES, MODEL_INDEX


@pytest.fixture
def snapshot(tmp_path):
    for name in FILES:
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True)
        file.touch()
    for name, config in {
        "model_index.json": MODEL_INDEX,
        "condition_encoder/config.json": _CONDITION_CONFIG,
        "transformer/config.json": _DIT_CONFIG,
        "scheduler/scheduler_config.json": _SCHEDULER_CONFIG,
        "text_encoder/config.json": _TEXT_CONFIG,
        "vae/config.json": _VAE_CONFIG,
    }.items():
        (tmp_path / name).write_text(json.dumps(config), encoding="utf-8")
    _validate_snapshot(tmp_path)
    return tmp_path


@pytest.mark.parametrize("malformed", ['"num_train_timesteps": true', '"num_train_timesteps": 8,'])
def test_scheduler_metadata_rejects_wrong_types_and_duplicates(snapshot, malformed):
    scheduler = snapshot / "scheduler/scheduler_config.json"
    contents = scheduler.read_text(encoding="utf-8")
    if malformed.endswith(","):
        contents = "{" + malformed + contents[1:]
    else:
        contents = contents.replace('"num_train_timesteps": 1', malformed)
    scheduler.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="num_train_timesteps"):
        _validate_snapshot(snapshot)
