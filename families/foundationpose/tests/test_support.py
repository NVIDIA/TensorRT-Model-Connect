# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.foundationpose.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_onnx_identity_and_build_selectors():
    refiner, scorer = "refine_model.onnx", "score_model.onnx"
    for files in ((), (refiner,), (scorer,)):
        assert describe(ModelMetadata({}, {}, files)) is None
    support = describe(ModelMetadata({}, {}, (refiner, scorer)))
    assert support is not None
    assert support.default_task == "pose_hypotheses_crops_to_refined_poses"
    assert support.tasks == (support.default_task, "pose_hypothesis_refinement")
