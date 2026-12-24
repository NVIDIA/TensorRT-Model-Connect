# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from families.voice_isolator import model
from families.voice_isolator.config import OFFLINE_CONFIG


def test_checkpoint_metadata_and_weights_share_one_reader(monkeypatch):
    tensor = np.array([1.0, 2.0], dtype=np.float32)

    class Reader:
        def __init__(self):
            self.calls = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def metadata(self):
            self.calls.append("metadata")
            return {
                "format": "inworld-voice-isolation",
                "voice_policy": "foreground",
                "config": json.dumps(OFFLINE_CONFIG),
            }

        def keys(self):
            self.calls.append("keys")
            return ["weight"]

        def get_tensor(self, key):
            self.calls.append(f"get_tensor:{key}")
            return tensor

    reader = Reader()
    safe_open = Mock(return_value=reader)
    monkeypatch.setattr(model, "safe_open", safe_open)

    config, weights = model._load_checkpoint(Path("checkpoint.safetensors"))

    assert config == OFFLINE_CONFIG
    assert weights["weight"] is tensor
    assert reader.calls == ["metadata", "keys", "get_tensor:weight"]
    safe_open.assert_called_once_with(Path("checkpoint.safetensors"), framework="np")


@pytest.mark.parametrize("precision", ["bf16", "int8"])
def test_build_rejects_unsupported_precision(precision):
    request = Mock(
        dynamic_kv_cache=False, task="audio_to_audio", backend="trt", precision=precision
    )
    with pytest.raises(ValueError, match="fp16 or FP32"):
        model.build(request, Mock())


@pytest.mark.parametrize("precision", ["fp16", "FP16", "fp32"])
def test_build_passes_the_precision_to_the_engine(monkeypatch, tmp_path, precision):
    from families.voice_isolator import graph

    compile_engine = Mock(return_value=b"plan")
    monkeypatch.setattr(graph, "compile_engine", compile_engine)
    monkeypatch.setattr(model, "_load_checkpoint", Mock(return_value=(OFFLINE_CONFIG, {})))
    request = Mock(
        model_dir=tmp_path,
        dynamic_kv_cache=False,
        task="audio_to_audio",
        backend="trt",
        precision=precision,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        quantization=None,
        fp32_layers=None,
        mtp_seq_len=None,
        max_sequence_length=None,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        verbose=False,
    )
    model.build(request, Mock())
    compile_engine.assert_called_once_with({}, OFFLINE_CONFIG, 801, False, precision.lower(), None)


@pytest.mark.parametrize(
    ("precision", "quantization", "message"),
    [("fp32", "fp8", "FP8 needs precision fp16"), ("fp16", "int8", "fp8 or none")],
)
def test_build_rejects_unsupported_quantization(precision, quantization, message):
    request = Mock(
        dynamic_kv_cache=False,
        task="audio_to_audio",
        backend="trt",
        precision=precision,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        quantization=quantization,
    )
    with pytest.raises(ValueError, match=message):
        model.build(request, Mock())
