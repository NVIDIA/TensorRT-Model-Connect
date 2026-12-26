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
from tools.e2e_evidence import evidence_enabled, record_allclose_comparison, record_evidence

FAMILY = "sam_hq"
TASKS = frozenset({"image_to_spatial_features"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# The fp32 build is compared elementwise (atol 0.001, rtol 0.0001). A case may instead bound
# the relative L2 error and the cosine of each map (``max_relative_error``, ``min_cosine``).
# Measured for fp16 on B200 / B300 (TensorRT 11.5, both images, both maps): relative error
# at most 0.0022 / 0.0033, cosine at least 0.999991 / 0.999988.


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select sam_hq with an explicit E2E selector")
    manifest, case = CASES[case_name]
    assert manifest["family"] == FAMILY and manifest["task"] in TASKS
    record_evidence("inputs", {"manifest": manifest})
    import torch
    from PIL import Image
    from transformers import SamHQModel, SamImageProcessor

    model_dir = os.environ.get("TRTMC_SAM_HQ_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_sam_hq.so").is_file()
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
    processor = SamImageProcessor.from_pretrained(model_dir)
    reference, loading = SamHQModel.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    assert not loading["missing_keys"]
    assert not loading["mismatched_keys"]
    reference = reference.eval()
    generator = np.random.default_rng(465)
    for index, side in enumerate((173, 1024)):
        source = generator.integers(0, 256, (side, side, 3), dtype=np.uint8)
        image = Image.fromarray(source)
        path = tmp_path / f"input-{index}.png"
        image.save(path)
        record_evidence("inputs", {"image": path, "sample_index": index})
        record_evidence("native", None)
        record_evidence("reference", None)
        record_evidence("views", [])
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
        if evidence_enabled():
            try:
                maps = {
                    item["name"]: np.asarray(item["values"], dtype=np.float32).reshape(
                        item["shape"]
                    )
                    for item in actual["maps"]
                }
                record_evidence("native", {"features": maps.pop("image_embeddings"), **maps})
            except (KeyError, TypeError, ValueError):
                record_evidence("native", actual)
        inputs = processor(images=image, return_tensors="pt", input_data_format="channels_last")
        assert tuple(inputs["pixel_values"].shape) == (1, 3, 1024, 1024)
        with torch.inference_mode():
            outputs = reference.vision_encoder(inputs["pixel_values"])
            expected = [
                outputs.last_hidden_state,
                outputs.intermediate_embeddings[0].permute(0, 3, 1, 2),
            ]
        record_evidence("reference", {"features": expected[0][0], "early_features": expected[1][0]})
        height, width = inputs["pixel_values"].shape[-2:]
        assert actual["processed_image_height"] == height
        assert actual["processed_image_width"] == width
        assert len(actual["maps"]) == len(expected) == 2
        for name, native, features in zip(
            ("image_embeddings", "early_features"), actual["maps"], expected
        ):
            features = features.numpy()[0]
            assert native["shape"] == list(features.shape)
            assert native["name"] == name
            assert native["axes"] == ["channel", "y", "x"]
            assert native["stride_y"] == native["stride_x"] == 16
            values = np.asarray(native["values"], dtype=np.float32).reshape(features.shape)
            assert np.isfinite(values).all()
            if "max_relative_error" in case:
                _check_relative(f"{name} for image {index}", values, features, case)
                continue
            np.testing.assert_allclose(values, features, atol=0.001, rtol=0.0001)
            record_allclose_comparison(
                f"{name} for image {index}", values, features, atol=0.001, rtol=0.0001
            )
        transform = actual["source_to_processed"]
        assert transform["scale_y"] == transform["scale_x"] == pytest.approx(1024 / side)
        assert transform["offset_y"] == transform["offset_x"] == 0.0
        assert transform["coordinates"] == "image_edges"


def _check_relative(label, values, features, case):
    relative = float(np.linalg.norm(values - features) / np.linalg.norm(features))
    cosine = float(
        np.dot(values.ravel(), features.ravel())
        / (np.linalg.norm(values) * np.linalg.norm(features))
    )
    limit, floor = float(case["max_relative_error"]), float(case["min_cosine"])
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "checks": [
                {
                    "name": "relative_error",
                    "label": "||native - reference|| / ||reference||",
                    "scope": "independent_reference",
                    "actual": relative,
                    "operator": "<=",
                    "expected": limit,
                    "passed": relative <= limit,
                },
                {
                    "name": "cosine",
                    "label": "Cosine of native and reference",
                    "scope": "independent_reference",
                    "actual": cosine,
                    "operator": ">=",
                    "expected": floor,
                    "passed": cosine >= floor,
                },
            ],
        },
    )
    assert relative <= limit, f"{label}: relative error {relative} above {limit}"
    assert cosine >= floor, f"{label}: cosine {cosine} below {floor}"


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
