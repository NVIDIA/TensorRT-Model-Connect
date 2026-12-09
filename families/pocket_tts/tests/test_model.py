# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest

from families.pocket_tts.model import _unique_object, build
from .test_e2e import RELATIVE_L2_MAX, waveform_error


@pytest.mark.parametrize(
    "option,exception,reason",
    [
        ({"precision": "bf16"}, ValueError, "requires text_to_speech, the trt backend and FP32"),
        ({"max_batch_size": 2}, ValueError, "requires batch-one"),
        ({"max_sequence_length": 128}, ValueError, r"sequence length.*\[164, 1024\]"),
        ({"max_sequence_length": 163}, ValueError, r"sequence length.*\[164, 1024\]"),
        ({"max_sequence_length": 1025}, ValueError, r"sequence length.*\[164, 1024\]"),
        ({"dynamic_kv_cache": True}, NotImplementedError, "does not support dynamic_kv_cache"),
        ({"fp32_layers": (0,)}, ValueError, "does not support precision overrides"),
        ({"graph_transform": lambda graph: graph}, ValueError, "unsupported build option"),
    ],
)
def test_build_rejects_unimplemented_options(tmp_path, option, exception, reason):
    options = {"precision": "fp32", **option}
    request = BuildRequest(tmp_path, tmp_path / "unused", "pocket_tts", "text_to_speech", **options)
    with pytest.raises(exception, match=reason):
        build(request, None)


@pytest.mark.parametrize("maximum", [164, 1024])
def test_build_accepts_sequence_boundaries(tmp_path, maximum):
    request = BuildRequest(
        tmp_path,
        tmp_path / "unused",
        "pocket_tts",
        "text_to_speech",
        precision="fp32",
        max_sequence_length=maximum,
    )
    with pytest.raises(FileNotFoundError, match="config.json"):
        build(request, None)


def test_duplicate_checkpoint_configuration_keys_are_rejected():
    with pytest.raises(ValueError, match="duplicate.*channels"):
        _unique_object([("channels", 1), ("channels", 2)])


def test_pcm_metric_rejects_shifted_and_silent_audio():
    reference = (np.sin(np.arange(1920) / 17.0) * 0.08).astype(np.float32)
    assert waveform_error(reference, reference) == 0
    assert waveform_error(np.roll(reference, 12), reference) > RELATIVE_L2_MAX
    assert waveform_error(np.zeros_like(reference), reference) > RELATIVE_L2_MAX
    with pytest.raises(AssertionError):
        waveform_error(reference, reference[:-1])
