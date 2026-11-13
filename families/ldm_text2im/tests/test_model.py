# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.ldm_text2im.model import validate_scheduler


@pytest.mark.parametrize("change", [{"prediction_type": "v_prediction"}, {"clip_sample": True},
    {"thresholding": True}, {"set_alpha_to_one": False}, {"timestep_spacing": "trailing"}])
def test_alternate_scheduler_dataflows_are_rejected(change):
    config = {"prediction_type": "epsilon", "clip_sample": False, "thresholding": False,
              "set_alpha_to_one": True, "timestep_spacing": "leading"}
    with pytest.raises(NotImplementedError, match="deterministic DDIM"):
        validate_scheduler(SimpleNamespace(**{**config, **change}))
