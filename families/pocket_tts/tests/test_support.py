# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

from tensorrt_model_connect.model_support import ModelMetadata

from families.pocket_tts.support import VOICE_FILE, _FLOW, _MIMI, describe


def test_support_requires_mlx_layout_and_conditioning():
    config = {"model_type": "pocket_tts", "flow_lm": deepcopy(_FLOW), "mimi": deepcopy(_MIMI)}
    files = ("model.safetensors", VOICE_FILE)
    info = describe(ModelMetadata(config, {}, files))
    assert info.default_task == "text_to_speech"
    assert info.tasks == ("text_to_speech",)
    assert info.default_precision == "fp32"
    assert describe(ModelMetadata(config, {}, ("model.safetensors",))) is None
    config["mimi"]["channels"] = True
    assert describe(ModelMetadata(config, {}, files)) is None
    assert (
        describe(ModelMetadata({"model_type": "pocket_tts", "hidden_size": 1024}, {}, files))
        is None
    )
