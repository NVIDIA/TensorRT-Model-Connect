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
    adapter.processor = lambda *, text, return_tensors: {"input_ids": torch.ones((1, len(text[0])), dtype=torch.long)}
    adapter.host = SimpleNamespace(
        Error=InputError, timed=lambda f: (f(), 0.0), load_image=lambda path: SimpleNamespace(size=(128, 128)),
        deferred_values=lambda shape, data: {**shape, **data}, invocation=lambda observation, ms: observation,
    )
    adapter.spec = SimpleNamespace(device="cpu", dtype=torch.float32)
    for invalid in ({}, {"query": 3}, {"query": ""}, {"query": "x" * 16385}, {"query": "x" * 129},
                    {"query": "<|image_pad|>"}, {"query": "x", "image_path": "both.png"}, {"image_path": "wrong-size.png"}):
        with pytest.raises(InputError):
            adapter.invoke(invalid, None)
    assert not calls
    valid = adapter.invoke({"query": "ok"}, None)
    assert calls == [2] and valid["num_vectors"] == 2 and valid["dim"] == 128
