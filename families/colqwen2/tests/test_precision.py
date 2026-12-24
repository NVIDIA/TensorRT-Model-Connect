# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 engines of a tiny random model against the FP32 engines."""

import pytest
from tensorrt_model_connect import BuildRequest
from families.colqwen2.model import build, compile_engine
from families.colqwen2.support import describe
from families.colqwen2.tests.tiny import run_engine, text_inputs, tiny_model
from tensorrt_model_connect.model_support import ModelMetadata


def test_bf16_is_the_default():
    support = describe(ModelMetadata(config={"model_type": "colqwen2"}, model_index={}))
    assert support.default_precision == "bf16"


def test_fp16_is_not_qualified(tmp_path):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="colqwen2",
        task="multi_vector_retrieval",
        precision="fp16",
    )
    with pytest.raises(ValueError, match="BF16 or FP32"):
        build(request, None)


def test_bf16_engines_follow_fp32():
    torch = pytest.importorskip("torch")
    config, weights = tiny_model()
    pixels = {"pixel_values": torch.randn(64, 96)}
    results = {}
    for precision in ("fp32", "bf16"):
        plans = [
            compile_engine(weights, config, mode, capacity=48, image_size=32, precision=precision)
            for mode in ("vision", "text")
        ]
        features = run_engine(plans[0], pixels)["image_features"]
        inputs = dict(text_inputs(33), image_features=features[0])
        results[precision] = (features, run_engine(plans[1], inputs)["embeddings"][0, :33])
    for a, b in zip(results["fp32"], results["bf16"]):
        assert torch.isfinite(b).all()
        cosine = torch.nn.functional.cosine_similarity(
            a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
        )
        assert cosine.min() > 0.99, cosine.min()
