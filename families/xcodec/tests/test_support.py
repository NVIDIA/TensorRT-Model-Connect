# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


@pytest.mark.parametrize(
    "config",
    [{"model_type": "xcodec"}, {"architectures": ["XcodecModel"]}],
    ids=["model-type", "architecture"],
)
def test_xcodec_checkpoint_resolves_audio_codec_defaults(config):
    metadata = ModelMetadata(config=config, model_index={})

    family, support = resolve_family(metadata)

    assert family == "xcodec"
    assert support.tasks == ("audio_codec",)
    assert support.default_task == "audio_codec"
    assert support.default_precision == "fp32"
