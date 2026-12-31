# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned checkpoint -> bundle -> native task -> independent CPU reference."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

FAMILY = "ovis2"
TASKS = frozenset({"image_to_spatial_features"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
# The fp32 manifest pins the checkpoint; every manifest uses the same Hub revision.
MANIFEST = next(m for m in MANIFESTS if m["name"] == "ovis2-1b-image-features")
assert all(
    (m["hf_id"], m["hf_revision"]) == (MANIFEST["hf_id"], MANIFEST["hf_revision"])
    for m in MANIFESTS
)
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@pytest.mark.parametrize("case_name", list(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select ovis2 with an explicit E2E selector")
    manifest, case = CASES[case_name]
    import torch
    from PIL import Image
    from transformers import Ovis2Model, Ovis2ImageProcessor

    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_OVIS2_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_ovis2.so").is_file()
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
    processor = Ovis2ImageProcessor.from_pretrained(model_dir)
    reference, loading = Ovis2Model.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    assert not loading["missing_keys"]
    assert not loading["mismatched_keys"]
    reference = reference.eval()
    pixels = np.random.default_rng(515).integers(0, 256, (448, 448, 3), dtype=np.uint8)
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
        assert tuple(inputs["pixel_values"].shape) == (1, 3, 448, 448)
        assert inputs["grids"].tolist() == [[1, 1]]
        with torch.inference_mode():
            expected = (
                reference.get_image_features(pixel_values=inputs["pixel_values"])
                .pooler_output.reshape(1, 16, 16, 896)
                .permute(0, 3, 1, 2)
            )
            expected = [expected]
        height, width = inputs["pixel_values"].shape[-2:]
        assert actual["processed_image_height"] == height
        assert actual["processed_image_width"] == width
        assert len(actual["maps"]) == len(expected) == 1
        for native, features in zip(actual["maps"], expected):
            features = features.numpy()[0]
            assert native["shape"] == list(features.shape)
            assert native["name"] == "image_features"
            assert native["axes"] == ["channel", "y", "x"]
            assert native["stride_y"] == native["stride_x"] == 28
            values = np.asarray(native["values"], dtype=np.float32).reshape(features.shape)
            record_evidence("native", values)
            record_evidence("reference", features)
            assert np.isfinite(values).all()
            if "thresholds" not in case:
                np.testing.assert_allclose(values, features, atol=0.001, rtol=0.0001)
                continue
            # Reduced-precision builds: bounds on the whole map and on every 28x28 cell.
            limits = case["thresholds"]
            native_rows = values.reshape(values.shape[0], -1).T.astype(np.float64)
            reference_rows = features.reshape(features.shape[0], -1).T.astype(np.float64)
            cosines = (native_rows * reference_rows).sum(1) / (
                np.linalg.norm(native_rows, axis=1) * np.linalg.norm(reference_rows, axis=1)
            )
            relative_l2 = np.linalg.norm(native_rows - reference_rows) / np.linalg.norm(
                reference_rows
            )
            largest = float(np.abs(native_rows - reference_rows).max())
            record_evidence(
                "metrics",
                {"max_abs": largest, "relative_l2": relative_l2, "min_cosine": cosines.min()},
            )
            assert largest <= limits["max_abs"], largest
            assert relative_l2 <= limits["max_relative_l2"], relative_l2
            assert cosines.min() >= limits["min_cosine"], cosines.min()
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
