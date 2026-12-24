# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned checkpoint -> bundle -> native task -> independent CPU reference.

The FP32 case must match the FP32 reference features element by element. A case with
``feature_bounds`` (fp16 bundle) bounds the mean and smallest per-position cosine
similarity and the relative L2 distance of the features instead."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "kosmos2_5"
TASKS = frozenset({"image_to_spatial_features"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def _within_bounds(values, features, bounds):
    """Per-position cosine similarity and relative L2 distance of ``[C, H, W]`` features."""
    native, reference = values.reshape(len(values), -1), features.reshape(len(features), -1)
    cosine = (native * reference).sum(0) / (
        np.linalg.norm(native, axis=0) * np.linalg.norm(reference, axis=0)
    )
    distance = float(np.linalg.norm(native - reference) / np.linalg.norm(reference))
    measured = {
        "mean_cosine": float(cosine.mean()),
        "min_cosine": float(cosine.min()),
        "relative_l2": distance,
    }
    record_evidence("native", measured)
    print(f"feature agreement {measured} (bounds {bounds})")
    assert measured["mean_cosine"] >= bounds["mean_cosine"]
    assert measured["min_cosine"] >= bounds["min_cosine"]
    assert measured["relative_l2"] <= bounds["relative_l2"]


@pytest.mark.parametrize("case_name", list(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select kosmos2_5 with an explicit E2E selector")
    import torch
    from PIL import Image
    from transformers import Kosmos2_5ForConditionalGeneration, Kosmos2_5ImageProcessor

    manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_KOSMOS2_5_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_kosmos2_5.so").is_file()
    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=Path(model_dir),
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
        )
    )
    torch.set_num_threads(4)
    processor = Kosmos2_5ImageProcessor.from_pretrained(model_dir)
    reference, loading = Kosmos2_5ForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    assert not loading["missing_keys"]
    assert not loading["mismatched_keys"]
    reference = reference.eval()
    pixels = np.random.default_rng(511).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    # Native-resolution single-canvas inputs preserve the published processor defaults.
    for index, source in enumerate((pixels, pixels[::-1].copy())):
        image = Image.fromarray(source)
        path = tmp_path / f"input-{index}.png"
        image.save(path)
        record_evidence("inputs", {"image": path})
        result = subprocess.run(
            [
                str(binary),
                "extract-features",
                str(bundle),
                "--runtime-root",
                str(runtime),
                "--task",
                manifest["task"],
                "--image",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        actual = json.loads(result.stdout)
        inputs = processor(images=image, return_tensors="pt")
        assert tuple(inputs["flattened_patches"].shape) == (1, 4096, 770)
        assert inputs["attention_mask"].all()
        with torch.inference_mode():
            expected = (
                reference.vision_model(
                    flattened_patches=inputs["flattened_patches"],
                    attention_mask=inputs["attention_mask"],
                )
                .last_hidden_state.reshape(1, 64, 64, 1536)
                .permute(0, 3, 1, 2)
            )
            expected = [expected]
        height = width = 1024
        assert actual["processed_image_height"] == height
        assert actual["processed_image_width"] == width
        assert len(actual["maps"]) == len(expected) == 1
        for native, features in zip(actual["maps"], expected):
            features = features.numpy()[0]
            assert native["shape"] == list(features.shape)
            assert native["name"] == "document_features"
            assert native["axes"] == ["channel", "y", "x"]
            assert native["stride_y"] == native["stride_x"] == 16
            values = np.asarray(native["values"], dtype=np.float32).reshape(features.shape)
            assert np.isfinite(values).all()
            record_evidence("native", values)
            record_evidence("reference", features)
            if "feature_bounds" in case:
                _within_bounds(values, features, case["feature_bounds"])
            else:
                assert manifest["precision"] == "fp32"
                np.testing.assert_allclose(values, features, atol=0.001, rtol=0.0001)
        transform = actual["source_to_processed"]
        assert transform["scale_y"] == transform["scale_x"] == 1.0
        assert transform["offset_y"] == transform["offset_x"] == 0.0
        assert transform["coordinates"] == "image_edges"


def _selected(config, case_name):
    models = set()
    for value in config.getoption("--e2e-model") or []:
        models.update(value.split(","))
    selected_file = config.getoption("--e2e-models-file")
    if selected_file:
        models.update(
            line.strip()
            for line in Path(selected_file).read_text().splitlines()
            if not line.lstrip().startswith("#")
        )
    cases = set()
    for value in config.getoption("--e2e-testcase") or []:
        cases.update(value.split(","))
    return (
        bool(models or cases)
        and (not models or bool(models & {FAMILY, case_name}))
        and (not cases or case_name in cases)
    )
