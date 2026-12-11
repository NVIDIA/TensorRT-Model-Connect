# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from families.colqwen2.reference.adapter import Adapter


def test_reference_rejects_invalid_queries_before_model_and_recovers():
    calls = []

    class InputError(Exception):
        pass

    def model(**inputs):
        calls.append(inputs["input_ids"].shape[1])
        return SimpleNamespace(embeddings=torch.ones(1, calls[-1], 128))

    adapter = Adapter.__new__(Adapter)
    adapter.model = model
    def processor(*, return_tensors, text=None, images=None):
        rows = 75 if images is not None else len(text[0])
        return {"input_ids": torch.ones((1, rows), dtype=torch.long)}

    adapter.processor = processor
    adapter.host = SimpleNamespace(
        Error=InputError, timed=lambda f: (f(), 0.0),
        load_image=lambda path: SimpleNamespace(size=(224, 224) if path == "doc.png" else (128, 128)),
        deferred_values=lambda shape, data: {**shape, **data}, invocation=lambda observation, ms: observation,
    )
    adapter.spec = SimpleNamespace(device="cpu", dtype=torch.float32)
    for invalid in ({}, {"query": 3}, {"query": ""}, {"query": "x" * 16385}, {"query": "x" * 129},
                    {"query": "<|image_pad|>"}, {"query": "x", "image_path": "both.png"}, {"image_path": "wrong-size.png"}):
        with pytest.raises(InputError):
            adapter.invoke(invalid, None)
    assert not calls
    for inputs, rows in (({"query": "ok"}, 2), ({"image_path": "doc.png"}, 75)):
        for extra in ({"batch_size": 2}, {"batch_size": True}, {"batch_size": 1.0},
                      {"config": {"scale": 1}}, {"config": None}, {"config": []}):
            with pytest.raises(InputError):
                adapter.invoke({**inputs, **extra}, None)
        for extra in ({}, {"config": {}}, {"batch_size": 1, "config": {}}):
            valid = adapter.invoke({**inputs, **extra}, None)
            assert valid["num_vectors"] == rows and valid["dim"] == 128
    assert calls == [2, 2, 2, 75, 75, 75]
