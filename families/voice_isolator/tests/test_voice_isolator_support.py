# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from tensorrt_model_connect.model_support import ModelMetadata
from families.voice_isolator.support import describe


def test_official_snapshot_sentinels():
    support = describe(
        ModelMetadata({}, {}, ("denoiser.safetensors", "denoiser_realtime.safetensors"))
    )
    assert support.tasks == ("speech_to_speech",)
    assert support.default_task == "speech_to_speech"
    assert support.default_precision == "fp32"


@pytest.mark.parametrize(
    "files",
    [(), ("model.safetensors",), ("denoiser.safetensors",), ("denoiser_realtime.safetensors",)],
)
def test_unrelated_or_incomplete_snapshots(files):
    assert describe(ModelMetadata({}, {}, files)) is None
