# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native EfficientLoFTR keypoint matching against the pinned reference."""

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
FAMILY = "efficientloftr"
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
        pytest.skip("select EfficientLoFTR E2E explicitly")
    if cases and case_name not in cases:
        pytest.skip("another E2E case was selected")


def _fixtures(tmp_path):
    from PIL import Image

    files = []
    for name in ("aloe-left.jpg", "aloe-right.jpg"):
        image_path = TESTS / "data" / name
        record_evidence("input_image", image_path)
        with Image.open(image_path) as source:
            gray = source.convert("L").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        target = tmp_path / Path(name).with_suffix(".png")
        gray.convert("RGB").save(target)
        files.append(target)
    return files


def _reference(root, files):
    import torch
    from PIL import Image
    from transformers import EfficientLoFTRForKeypointMatching, EfficientLoFTRImageProcessor

    model, loading = EfficientLoFTRForKeypointMatching.from_pretrained(
        root,
        attn_implementation="eager",
        local_files_only=True,
        output_loading_info=True,
    )
    assert not any(loading[key] for key in ("missing_keys", "mismatched_keys", "unexpected_keys"))
    model.eval()
    processor = EfficientLoFTRImageProcessor.from_pretrained(root, local_files_only=True)
    with Image.open(files[0]) as first, Image.open(files[1]) as second:
        inputs = processor([first, second], do_resize=False, return_tensors="pt")
    with torch.inference_mode():
        output = model(**inputs)
    reference = processor.post_process_keypoint_matching(output, [[(HEIGHT, WIDTH)] * 2])[0]
    candidates = output.matches.shape[-1]
    indices = [
        np.flatnonzero((ids >= 0) & (scores > 0))
        for ids, scores in zip(
            output.matches[0].numpy(), output.matching_scores[0].numpy(), strict=True
        )
    ]
    return candidates, np.column_stack(
        (
            reference["keypoints0"].numpy(),
            reference["keypoints1"].numpy(),
            indices[0],
            indices[1],
            reference["matching_scores"].numpy(),
        )
    )


def _side_rows(rows, side):
    """Rows of one image keyed by the grid position of that image's matched point."""
    return {int(row[4 + side]): row for row in rows}


def _compare_sets(actual, reference, case):
    """Bounds for 16-bit builds.

    A grid position agrees when both runs match it and its matched point lies within
    ``pixel_atol`` (a near-tie can move a match to the neighbouring cell, 8 pixels away).
    At least ``min_match_overlap`` of all matched positions must agree, and agreeing
    positions keep their score within ``score_atol``.
    """
    agreeing = 0
    union = 0
    worst_score = 0.0
    for side in (0, 1):
        found = _side_rows(actual, side)
        expected = _side_rows(reference, side)
        union += len(found.keys() | expected.keys())
        columns = slice(2 * side, 2 * side + 2)
        for position in found.keys() & expected.keys():
            shift = np.abs(found[position][columns] - expected[position][columns]).max()
            if shift > case["pixel_atol"]:
                continue
            agreeing += 1
            if side == 0:
                worst_score = max(
                    worst_score, abs(float(found[position][6] - expected[position][6]))
                )
    overlap = agreeing / union
    record_evidence("match_overlap", {"overlap": overlap, "max_score_error": worst_score})
    assert overlap >= case["min_match_overlap"], overlap
    assert worst_score <= case["score_atol"], worst_score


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
    runner = native_build / "test_efficientloftr_runtime"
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
        assert result["first_count"] == result["second_count"] == candidates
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
