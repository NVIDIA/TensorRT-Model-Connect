# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import json
import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from families.mistral4.weights import WeightReader


def checkpoint(tmp_path, tensor):
    save_file({"model.weight": tensor}, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.weight": "model.safetensors"}})
    )


def test_archived_bf16_values_roundtrip_to_exact_fp32(tmp_path):
    from contextlib import contextmanager

    source = torch.tensor([[0.13, -3.0, 0.005], [1.0, 0.0, 25.0]], dtype=torch.bfloat16)
    checkpoint(tmp_path, source)
    reader = WeightReader(tmp_path, {"model.weight": [2, 3]})

    class Writer:
        @contextmanager
        def open_section(self, name):
            assert name == "weights.layer0.0"
            self.output = io.BytesIO()
            yield self.output

    writer = Writer()
    try:
        metadata = reader.archive(writer, {"layer0": {"weight": "model.weight"}})
        assert metadata["layer0"][0]["shape"] == [2, 3]
        words = np.frombuffer(writer.output.getvalue(), dtype="<u2").astype(np.uint32) << 16
        np.testing.assert_array_equal(words.view(np.float32).reshape(2, 3), source.float().numpy())
        module = reader.assign(torch.nn.Linear(3, 2, bias=False), {"weight": "model.weight"})
        assert torch.equal(module.weight, source.float())
    finally:
        reader.close()


@pytest.mark.parametrize(
    "tensor,shape", [(torch.zeros(2, 3), [2, 3]), (torch.zeros(2, 3, dtype=torch.bfloat16), [3, 2])]
)
def test_non_bf16_or_wrong_shaped_weights_are_rejected(tmp_path, tensor, shape):
    checkpoint(tmp_path, tensor)
    with pytest.raises(ValueError):
        WeightReader(tmp_path, {"model.weight": shape})
