# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native SuperGlue keypoint matching against the pinned reference."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

TESTS = Path(__file__).parent
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((TESTS / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
FAMILY = "superglue"
TASKS = frozenset(manifest["task"] for manifest in MANIFESTS)
HEIGHT, WIDTH = 480, 640


def pytest_generate_tests(metafunc):
    if "case_name" in metafunc.fixturenames:
        metafunc.parametrize("case_name", sorted(CASES))


def _select(config, case_name):
    def split(option):
        return {
            value.strip()
            for group in config.getoption(option) or ()
            for value in group.split(",")
            if value.strip()
        }

    manifest = CASES[case_name][0]
    models = split("--e2e-model")
    listed = config.getoption("--e2e-models-file")
    if listed:
        models.update(
            row.strip()
            for row in Path(listed).read_text(encoding="utf-8").splitlines()
            if row.strip() and not row.lstrip().startswith("#")
        )
    cases = split("--e2e-testcase")
    if not (models or cases) or (
        models and models.isdisjoint({FAMILY, manifest["name"], case_name})
    ):
        pytest.skip("select SuperGlue E2E explicitly")
    if cases and case_name not in cases:
        pytest.skip("another E2E case was selected")


def _fixtures(tmp_path):
    from PIL import Image

    image_path = TESTS / "data" / "astronaut.png"
    record_evidence("source_photo", image_path)
    with Image.open(image_path) as source:
        gray = source.convert("L")

    files = []
    for name, crop in (
        ("first.png", (16, 48, 464, 384)),
        ("second.png", (32, 56, 480, 392)),
    ):
        target = tmp_path / name
        image = gray.crop(crop).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        image.convert("RGB").save(target)
        record_evidence("input_image", target)
        files.append(target)
    return files


def _reference(root, files):
    import torch
    from PIL import Image
    from transformers import SuperGlueForKeypointMatching, SuperGlueImageProcessor

    model, loading = SuperGlueForKeypointMatching.from_pretrained(
        root,
        attn_implementation="eager",
        local_files_only=True,
        output_loading_info=True,
    )
    assert not any(loading[key] for key in ("missing_keys", "mismatched_keys", "unexpected_keys"))
    model.eval()
    processor = SuperGlueImageProcessor.from_pretrained(root, local_files_only=True)
    with Image.open(files[0]) as first, Image.open(files[1]) as second:
        inputs = processor([first, second], do_resize=False, return_tensors="pt")
    with torch.inference_mode():
        output = model(**inputs)
    points = output.keypoints[0].numpy() * [WIDTH, HEIGHT]
    indices = output.matches[0, 0].numpy()
    scores = output.matching_scores[0, 0].numpy()
    mask = output.mask[0].numpy().astype(bool)
    first = np.flatnonzero(mask[0] & (indices >= 0) & (scores > 0))
    second = indices[first]
    assert np.all(mask[1, second])
    counts = tuple(int(side.sum()) for side in mask)
    return counts, np.column_stack(
        (
            points[0, first],
            points[1, second],
            first,
            second,
            scores[first],
        )
    )


def _compare_sets(actual, reference, case):
    """Bounds for the fp16 matcher.

    The detector stays fp32, so both runs see the same keypoints and a match is keyed
    by its keypoint index pair. At least ``min_match_overlap`` of all matched pairs must
    agree; agreeing pairs keep their pixels within ``pixel_atol`` and their score within
    ``score_atol``.
    """
    found = {(int(row[4]), int(row[5])): row for row in actual}
    expected = {(int(row[4]), int(row[5])): row for row in reference}
    shared = found.keys() & expected.keys()
    overlap = len(shared) / len(found.keys() | expected.keys())
    shift = max(float(np.abs(found[key][:4] - expected[key][:4]).max()) for key in shared)
    score = max(abs(float(found[key][6] - expected[key][6])) for key in shared)
    record_evidence(
        "match_overlap", {"overlap": overlap, "max_pixel_error": shift, "max_score_error": score}
    )
    assert overlap >= case["min_match_overlap"], overlap
    assert shift <= case["pixel_atol"], shift
    assert score <= case["score_atol"], score


def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    from huggingface_hub import snapshot_download

    _select(pytestconfig, case_name)
    MANIFEST, case = CASES[case_name]
    with evidence_stage("checkpoint"):
        model_dir = Path(
            snapshot_download(
                MANIFEST["hf_id"],
                revision=MANIFEST["hf_revision"],
                local_files_only=True,
            )
        )
        record_evidence(
            "checkpoint",
            {
                "repo_id": MANIFEST["hf_id"],
                "revision": MANIFEST["hf_revision"],
                "source": "pinned_snapshot",
                "revision_verified": True,
            },
        )
    record_evidence("manifest", MANIFEST)
    files = _fixtures(tmp_path)
    record_evidence("inputs", {"case_name": case_name, "images": files})
    with evidence_stage("reference"):
        candidates, reference = _reference(model_dir, files)
        assert len(reference) >= 20
    with evidence_stage("build"):
        bundle = tmp_path / MANIFEST["bundle"]
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=FAMILY,
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )

    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    runner = native_build / "test_superglue_runtime"
    if not runner.is_file():
        subprocess.run(
            ["cmake", "--build", str(native_build), "--target", runner.name, "--parallel", "2"],
            check=True,
            timeout=600,
        )
    with evidence_stage("runtime"):
        destination = tmp_path / "native.json"
        subprocess.run(
            [
                str(runner),
                str(bundle),
                os.environ["TRTMC_RUNTIME_ROOT"],
                *map(str, files),
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=240,
        )
        result = json.loads(destination.read_text(encoding="utf-8"))
        actual = np.asarray(result["matches"], dtype=np.float64)

    with evidence_stage("comparison"):
        record_evidence("native", actual)
        record_evidence("reference", reference)
        record_evidence("native_matches", destination)
        record_evidence("reference_matches", reference)
        assert (result["first_count"], result["second_count"]) == candidates
        assert np.isfinite(actual).all() and len(actual) >= 20
        if "min_match_overlap" in case:
            # fp16 moves a few near-tie matches; bound the overlap and the shared rows.
            record_evidence(
                "thresholds",
                {key: case[key] for key in ("min_match_overlap", "pixel_atol", "score_atol")},
            )
            _compare_sets(actual, reference, case)
            return
        record_evidence("thresholds", {"pixel_atol": 1, "score_atol": 0.002, "minimum_matches": 20})
        assert actual.shape == reference.shape
        np.testing.assert_array_equal(actual[:, 4:6], reference[:, 4:6])
        np.testing.assert_allclose(actual[:, :4], reference[:, :4], atol=1, rtol=0)
        np.testing.assert_allclose(actual[:, 6], reference[:, 6], atol=0.002, rtol=0)
