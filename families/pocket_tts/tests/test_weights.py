# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.pocket_tts.weights import _require_known_inference_keys


def test_rejects_unexpected_projection_bias():
    expected = {"flow_lm.transformer.layers.0.self_attn.in_proj.weight"}
    unknown = "flow_lm.transformer.layers.0.self_attn.in_proj.bias"
    with pytest.raises(ValueError, match="unexpected.*in_proj.bias"):
        _require_known_inference_keys([*expected, unknown], expected)


def test_accepts_the_unused_voice_encoder():
    expected = {"flow_lm.input_linear.weight"}
    _require_known_inference_keys(
        [*expected, "speaker_proj_weight", "mimi.encoder.init_conv1d.conv.conv.weight"], expected
    )


def test_voice_file_rejects_unexpected_tensor(tmp_path):
    from families.pocket_tts.weights import _read_voice

    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    path = tmp_path / "voice.safetensors"
    voice = torch.zeros(1, 125, 1024)
    save_file({"audio_prompt": voice, "speaker_bias": torch.ones(1)}, path)
    with pytest.raises(ValueError, match="contain only audio_prompt"):
        _read_voice(path)
    save_file({"audio_prompt": voice}, path)
    assert torch.equal(_read_voice(path), voice)
