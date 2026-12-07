# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

from families.canine import model
from tensorrt_model_connect import BuildRequest


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"precision": "bf16"}, "requires the trt backend and fp16 or fp32 precision"),
        ({"precision": "int8"}, "requires the trt backend and fp16 or fp32 precision"),
        ({"max_sequence_length": 3}, "sequence length must be between 4 and 2048"),
        ({"max_sequence_length": 2049}, "sequence length must be between 4 and 2048"),
        ({"max_batch_size": 2}, "requires batch, tensor and context parallel sizes of one"),
        ({"tensor_parallel_size": 2}, "requires batch, tensor and context parallel sizes of one"),
        ({"context_parallel_size": 2}, "requires batch, tensor and context parallel sizes of one"),
        ({"quantization": "fp8"}, "does not support quantization or per-layer precision"),
    ],
)
def test_rejects_unsupported_build_modes(tmp_path, options, error):
    request = BuildRequest(
        tmp_path, tmp_path / "out.bundle", "canine", "text_to_token_features", "fp32"
    )
    with pytest.raises(ValueError, match=error):
        model.build(replace(request, **options), None)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("hidden_size", 768.0),
        ("layer_norm_eps", 1e-5),
        ("architectures", ["CanineForQuestionAnswering"]),
    ],
)
def test_architecture_validates_checkpoint_before_graph(tmp_path, key, value):
    config = dict(model._CONFIG)
    config[key] = value
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        model._read_config(tmp_path)


@pytest.mark.parametrize(
    ("weight", "error"),
    [
        (np.zeros((1, 2), dtype=np.float16), "FP32"),
        (np.zeros((2, 1), dtype=np.float32), "shape"),
        (np.full((1, 2), np.inf, dtype=np.float32), "finite"),
    ],
)
def test_rejects_invalid_weights_before_tensor_use(tmp_path, weight, error):
    path = tmp_path / "weight.safetensors"
    save_file({"weight": weight}, path)
    with safe_open(path, framework="np") as weights:
        graph = model._Graph(
            SimpleNamespace(ElementWiseOperation=None, MatrixOperation=None), None, weights
        )
        with pytest.raises(ValueError, match=error):
            graph.read("weight", (1, 2))
