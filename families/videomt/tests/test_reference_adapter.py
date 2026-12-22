# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from types import SimpleNamespace

import torch

from families.videomt.reference.adapter import Adapter
from families.videomt.reference.validation import check_mask_agreement


def test_videomt_adapter_and_strict_mask_validator(monkeypatch, tmp_path):
    class _Proc:
        def __call__(self, *, videos, return_tensors):
            return {"pixel_values_videos": torch.zeros((1, 1, 3, 4, 4))}

        def post_process_semantic_segmentation(self, outputs, target_sizes):
            return [torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)]

    class _Model:
        def eval(self):
            return self

        def __call__(self, *, pixel_values_videos):
            return SimpleNamespace()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.4.0",
            AutoVideoProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: _Proc()),
            AutoModelForUniversalSegmentation=SimpleNamespace(from_pretrained=lambda *a, **k: _Model()),
        ),
    )
    host = SimpleNamespace(
        Error=ValueError,
        maybe_compile=lambda m, s: m,
        required=lambda req, k: req[k],
        load_image=lambda p: SimpleNamespace(height=2, width=2),
        timed=lambda fn: (fn(), 1.0),
        invocation=lambda obs, ms: SimpleNamespace(observation=obs, model_call_ms=ms),
    )
    spec = SimpleNamespace(model="fake/vmt", device="cpu", dtype=torch.float32, device_map=None, pretrained_kwargs=lambda: {}, model_kwargs=lambda: {})
    out = Adapter(spec, host).invoke({"image_path": str(tmp_path / "x.png")}, tmp_path)
    assert out.observation["mask"] == [0, 1, 1, 0]

    good = {"height": 2, "width": 2, "mask": [0, 1, 1, 0]}
    assert check_mask_agreement(good, good, {})[0] is True
    # Rejects mismatched geometry (1x4 vs 2x2) and non-integer labels.
    assert check_mask_agreement({"height": 1, "width": 4, "mask": [0, 1, 1, 0]}, good, {})[0] is False
    assert check_mask_agreement({"height": 2, "width": 2, "mask": [0.5, 1, 1, 0]}, good, {})[0] is False
