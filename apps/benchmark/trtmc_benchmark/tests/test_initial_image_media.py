# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from trtmc_benchmark.catalog import ManifestCatalog, resolve_case
from trtmc_benchmark.media import prepare_initial_image

Image = pytest.importorskip("PIL.Image")
REPO = Path(__file__).resolve().parents[4]


def _request(model: str, case: str, tmp_path: Path) -> tuple:
    descriptor = ManifestCatalog(REPO / "families").resolve(model)
    resolved = resolve_case(descriptor, tmp_path / "model.bundle", case_name=case)
    return resolved, dict(resolved.with_values(runtime_root=tmp_path).worker_request()["request"])


def test_initial_image_is_fitted_to_the_bundle_video_size(tmp_path):
    case, request = _request("svd-xt-fp16-l0", "svd-xt-fp16-l0", tmp_path)
    source = request["image_path"]
    prepare_initial_image(case, request, tmp_path)
    assert request["image_path"] != source
    with Image.open(request["image_path"]) as image:
        assert image.size == (576, 320) and image.mode == "RGB"


def test_a_flagged_initial_image_is_generated_at_the_bundle_size(tmp_path):
    case, request = _request("wan22-ti2v-5b-i2v-l0", "wan22-ti2v-5b-i2v-l0", tmp_path)
    assert "image_path" not in request
    prepare_initial_image(case, request, tmp_path)
    with Image.open(request["image_path"]) as image:
        assert image.size == (request["width"], request["height"]) == (672, 384)
    # The same input on every run.
    again = {key: value for key, value in request.items() if key != "image_path"}
    (tmp_path / "again").mkdir()
    prepare_initial_image(case, again, tmp_path / "again")
    assert Path(again["image_path"]).read_bytes() == Path(request["image_path"]).read_bytes()


def test_other_tasks_keep_their_images(tmp_path):
    case, request = _request("distilgpt2", None, tmp_path)
    before = dict(request)
    prepare_initial_image(case, request, tmp_path)
    assert request == before
