# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint ownership and automatic task selection require no model packages."""

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_checkpoint_has_one_owner():
    family, support = resolve_family(
        ModelMetadata({"model_size": "2b"}, {"_class_name": "Cosmos2VideoToWorldPipeline"})
    )
    assert family == "cosmos2_video"
    assert support.tasks == ("initial_image_text_to_video",)
    assert support.default_task == "initial_image_text_to_video"


def test_override_does_not_claim_recipe_revision(monkeypatch):
    from families.cosmos2_video.tests.test_e2e import _executed_manifest

    recipe = dict(hf_id="example/model", hf_revision="requested-pin")
    monkeypatch.setenv("TRTMC_COSMOS2_VIDEO_MODEL_DIR", "/local/override")
    actual = _executed_manifest(recipe)
    assert "hf_revision" not in actual
    assert actual["checkpoint_provenance"] == "unverified_local_override"
    assert recipe["hf_revision"] == "requested-pin"


def test_video_shape_is_checked_before_broadcasting(tmp_path, monkeypatch):
    import numpy as np
    import pytest
    from families.cosmos2_video.tests import test_e2e

    retained = []
    monkeypatch.setattr(test_e2e, "_record_comparison", lambda *args: retained.append(args))
    with pytest.raises(AssertionError, match="Video shapes"):
        test_e2e._validate_video_pair(
            tmp_path, "bad-shape", np.zeros((5, 128, 128, 3)), np.zeros((1, 128, 128, 3))
        )
    assert retained and not retained[0][-1][0]["passed"]
