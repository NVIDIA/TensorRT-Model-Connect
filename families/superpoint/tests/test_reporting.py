# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.superpoint.tests import test_e2e as e2e
from tools import e2e_evidence


@pytest.mark.parametrize("fault", ["image_width", "name", "shape", "stride_x", "value_count", None])
def test_records_observed_geometry_and_values_before_checks(tmp_path, fault):
    heatmap = np.arange(80, dtype=np.float32).reshape(1, 8, 10)
    dense = np.arange(96, dtype=np.float32).reshape(3, 4, 8)
    actual = {
        "processed_image_width": 639 if fault == "image_width" else 640,
        "processed_image_height": 480,
        "maps": [
            {"name": "score_map", "shape": list(heatmap.shape), "stride_x": 1, "stride_y": 1,
             "values": heatmap.ravel().tolist()},
            {"name": "unknown" if fault == "name" else "descriptors",
             "shape": [4, 3, 8] if fault == "shape" else list(dense.shape),
             "stride_x": 7 if fault == "stride_x" else 8, "stride_y": 8,
             "values": dense.ravel().tolist()},
        ],
    }
    if fault == "value_count":
        actual["maps"][1]["values"].pop()

    evidence = e2e_evidence.Evidence(tmp_path / "report", family="superpoint", case="dense", source_revision="0" * 40)
    token = e2e_evidence._ACTIVE.set(evidence)
    try:
        e2e._record_native("brick.png", actual)
        assert "reference" not in evidence.data
        if fault is None:
            e2e._compare_maps("brick.png", actual, (640, 480), heatmap, dense)
        else:
            with pytest.raises(ValueError if fault == "value_count" else AssertionError):
                e2e._compare_maps("brick.png", actual, (640, 480), heatmap, dense)
    finally:
        e2e_evidence._ACTIVE.reset(token)

    native, reference = evidence.data["native"], evidence.data["reference"]
    assert native["sample"] == reference["sample"] == "brick.png"
    assert native["processed_image_width"] == actual["processed_image_width"]
    assert reference["processed_image_width"] == 640
    observed = native["maps"][1]
    expected = reference["maps"][1]
    assert (observed["name"], observed["shape"], observed["stride_x"], observed["stride_y"]) == (
        actual["maps"][1]["name"], actual["maps"][1]["shape"], actual["maps"][1]["stride_x"], 8,
    )
    assert expected == {"name": "descriptors", "shape": list(dense.shape), "stride_x": 8, "stride_y": 8}
    np.testing.assert_array_equal(np.load(evidence.directory / reference["descriptors"]["artifact"]), dense)
    if fault in {"name", "value_count"}:
        assert observed["values"] == actual["maps"][1]["values"]
    else:
        saved = np.load(evidence.directory / native["descriptors"]["artifact"])
        assert list(saved.shape) == observed["shape"]
        np.testing.assert_array_equal(saved.ravel(), actual["maps"][1]["values"])
        assert len([item for item in evidence.data["artifacts"] if item["path"].endswith(".npy")]) == 4
