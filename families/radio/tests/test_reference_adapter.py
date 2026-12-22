# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import torch

from families.radio.reference.adapter import Adapter
from families.radio.reference.validation import check_radio_features


def test_radio_adapter_and_joint_patches_summary_validator(monkeypatch, tmp_path):
    radio_dir = tmp_path / "radio"
    radio_dir.mkdir()
    (radio_dir / "model.safetensors").write_bytes(b"")

    class _Model:
        def __init__(self, cfg):
            pass

        def load_state_dict(self, state, strict=True):
            pass

        def to(self, **kwargs):
            return self

        def eval(self):
            return self

        def __call__(self, tensor):
            return torch.ones((1, 4), dtype=torch.float32), torch.ones((1, 9, 4), dtype=torch.float32)

    monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(load_file=lambda path, device="cpu": {}))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.2.0",
            AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(auto_map={"AutoModel": "m.M"})),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers.dynamic_module_utils",
        SimpleNamespace(get_class_from_dynamic_module=lambda *a, **k: _Model),
    )
    host = SimpleNamespace(
        Error=ValueError,
        maybe_compile=lambda m, s: m,
        required=lambda req, k: req[k],
        load_image=lambda p: np.zeros((4, 4, 3), dtype=np.uint8),
        timed=lambda fn: (fn(), 1.0),
        deferred_values=lambda obs, vals: {**obs, **{k: v.tolist() for k, v in vals.items()}},
        invocation=lambda obs, ms: SimpleNamespace(observation=obs, model_call_ms=ms),
    )
    spec = SimpleNamespace(model=str(radio_dir), device="cpu", dtype=torch.float32, pretrained_kwargs=lambda: {})
    out = Adapter(spec, host).invoke({"image_path": str(tmp_path / "r.png")}, tmp_path)
    assert out.observation["last_hidden_state_shape"] == [1, 9, 4]
    assert out.observation["pooler_output_shape"] == [1, 4]

    ref = {"last_hidden_state": [1.0, 2.0, 3.0], "pooler_output": [0.5, 0.5]}
    assert check_radio_features(ref, ref, {})[0] is True
    # Rejects missing/zeroed summary even when patches match exactly.
    assert check_radio_features({"last_hidden_state": [1.0, 2.0, 3.0], "pooler_output": [0.0, 0.0]}, ref, {})[0] is False
