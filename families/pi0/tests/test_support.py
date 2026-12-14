# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.pi0.support import describe


def test_lerobot_pi0_owns_existing_robotics_task():
    result = describe(SimpleNamespace(config={"type": "pi0"}))
    assert result is not None
    assert result.tasks == ("images_state_text_to_action_chunk",)
    assert result.default_task == "images_state_text_to_action_chunk"
    assert result.default_precision == "fp32"


@pytest.mark.parametrize("config", [
    {},
    {"type": "pi05"},
    {"type": "pi0_fast"},
    {"model_type": "pi0", "architectures": ["PI0ForConditionalGeneration"]},
])
def test_unqualified_checkpoint_dialects_are_not_claimed(config):
    assert describe(SimpleNamespace(config=config)) is None
