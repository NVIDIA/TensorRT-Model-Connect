# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import numpy as np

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
    monkeypatch.setattr(model, "safe_open", lambda *_args, **_kwargs: reader)

    config, weights = model._load_checkpoint(Path("checkpoint.safetensors"))

    assert config == OFFLINE_CONFIG
    assert weights["weight"] is tensor
    assert reader.calls == ["metadata", "keys", "get_tensor:weight"]
