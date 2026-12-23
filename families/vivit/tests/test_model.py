# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest
from families.vivit.model import Graph, build, validate_config


def test_profile_rejections(tmp_path):
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build(
            BuildRequest(
                tmp_path, tmp_path / "test.bundle", "vivit", "video_classification", "bf16"
            ),
            None,
        )
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "test.bundle",
                "vivit",
                "video_classification",
                "fp32",
                dynamic_kv_cache=True,
            ),
            None,
        )


def test_missing_weight_and_invalid_tubelet():
    with pytest.raises(ValueError, match="missing checkpoint tensor"):
        Graph(None, {}, {}).weight("vivit.embeddings.cls_token")
    with pytest.raises(ValueError, match="tubelets must divide"):
        validate_config(dict(model_type="vivit", num_frames=31))


def test_classifier_requires_bias():
    graph = Graph(None, {}, {"classifier.weight": np.zeros((2, 4), dtype=np.float32)})
    with pytest.raises(ValueError, match=r"missing checkpoint tensor classifier\.bias"):
        graph.linear(None, "classifier")


def test_rejects_nonkinetics_head_before_loading_weights(tmp_path):
    from transformers import VivitConfig

    VivitConfig(num_labels=2).save_pretrained(tmp_path)
    request = BuildRequest(tmp_path, tmp_path / "test.bundle", "vivit", "video_classification", "fp32")
    with pytest.raises(ValueError, match="400-class"):
        build(request, None)
