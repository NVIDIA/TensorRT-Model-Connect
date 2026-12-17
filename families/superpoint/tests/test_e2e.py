# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real-image parity between the SuperPoint dense TensorRT task and upstream."""

import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tools.e2e_evidence import evidence_enabled, evidence_stage, record_allclose_comparison, record_evidence

FAMILY = "superpoint"
TASKS = frozenset({"image_to_spatial_features"})
MANIFEST = json.loads(
    (Path(__file__).parent / "manifests/superpoint-dense-grayscale.json").read_text()
)


def pytest_generate_tests(metafunc):
    if "case_name" in metafunc.fixturenames:
        metafunc.parametrize("case_name", [MANIFEST["testcases"][0]["name"]])


def _record_native(sample, result):
    if not evidence_enabled():
        return
    try:
        score_map, descriptors = result["maps"]
        if (score_map["name"], descriptors["name"]) == ("score_map", "descriptors"):
            result = {
                **result,
                "maps": [{k: v for k, v in item.items() if k != "values"} for item in result["maps"]],
                "scores": np.asarray(score_map["values"], dtype=np.float32).reshape(score_map["shape"]),
                "descriptors": np.asarray(descriptors["values"], dtype=np.float32).reshape(descriptors["shape"]),
            }
    except (KeyError, TypeError, ValueError, OverflowError):
        # Keep the raw response when malformed map metadata cannot describe its values.
        pass
    payload = result if isinstance(result, dict) else {"response": result}
    record_evidence("native", {**payload, "sample": sample})


def _compare_maps(sample, actual, image_size, heatmap, dense):
    record_evidence("reference", {
        "sample": sample, "processed_image_height": image_size[1], "processed_image_width": image_size[0],
        "maps": [{"name": name, "shape": list(values.shape), "stride_y": stride, "stride_x": stride}
                 for name, values, stride in (("score_map", heatmap, 1), ("descriptors", dense, 8))],
        "scores": heatmap, "descriptors": dense,
    })
    assert (actual["processed_image_height"], actual["processed_image_width"]) == (480, 640)
    assert [m["name"] for m in actual["maps"]] == ["score_map", "descriptors"]
    for data, expected, stride in zip(actual["maps"], (heatmap, dense), (1, 8)):
        assert data["shape"] == list(expected.shape)
        assert data["stride_y"] == data["stride_x"] == stride
        predicted = np.asarray(data["values"], dtype=np.float32).reshape(expected.shape)
        np.testing.assert_allclose(
            predicted,
            expected,
            atol=0.001,
            rtol=0.0001,
        )
        record_allclose_comparison(f"{sample} {data['name']}", predicted, expected, atol=0.001, rtol=0.0001)


def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    def selected(option):
        return {
            value.strip()
            for group in pytestconfig.getoption(option) or []
            for value in group.split(",")
            if value.strip()
        }

    models = selected("--e2e-model")
    models_file = pytestconfig.getoption("--e2e-models-file")
    if models_file:
        models.update(
            row.strip()
            for row in Path(models_file).read_text(encoding="utf-8").splitlines()
            if row.strip() and not row.lstrip().startswith("#")
        )
    cases = selected("--e2e-testcase")
    if not (models or cases) or (models and not {FAMILY, case_name} & models):
        pytest.skip("select the SuperPoint E2E explicitly")
    if cases and case_name not in cases:
        pytest.skip("another E2E case was selected")
    import torch
    from PIL import Image
    from torch.nn import functional as F
    from transformers import AutoModelForKeypointDetection
    from tensorrt_model_connect import BuildRequest, build

    from huggingface_hub import snapshot_download

    override = os.environ.get("TRTMC_SUPERPOINT_MODEL_DIR")
    with evidence_stage("checkpoint"):
        root = Path(override) if override else Path(
            snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True)
        )
        assert root.is_dir()
        record_evidence("checkpoint", {
            "repo_id": MANIFEST["hf_id"],
            "revision": MANIFEST["hf_revision"],
            "source": "local_override" if override else "pinned_snapshot",
            "revision_verified": not override,
        })
    record_evidence("manifest", MANIFEST)
    record_evidence("thresholds", {"atol": 0.001, "rtol": 0.0001})
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    binary = Path(os.environ["TRTMC_BINARY"])
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        request = BuildRequest(
            model_dir=root,
            output_path=bundle,
            family=FAMILY,
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            image_height=480,
            image_width=640,
        )
        for overrides in ({"image_height": 512}, {"image_width": 768}):
            with pytest.raises(ValueError, match="image size overrides must match"):
                build(replace(request, **overrides))
        build(request)
    torch.set_num_threads(4)
    model, loading = AutoModelForKeypointDetection.from_pretrained(
        root, local_files_only=True, output_loading_info=True
    )
    assert not loading["missing_keys"] and not loading["mismatched_keys"]
    model.eval()
    for sample in ("photo.jpg", "brick.png"):
        source = Path(__file__).parent / "data" / sample
        record_evidence("input_image", source)
        with Image.open(source) as image:
            gray = image.convert("L").resize((640, 480), Image.Resampling.BILINEAR)
        image_path = tmp_path / (source.stem + ".png")
        gray.convert("RGB").save(image_path)
        record_evidence("inputs", {"sample": sample, "image": image_path})
        record_evidence("native", None)
        record_evidence("reference", None)
        proc = subprocess.run(
            [
                str(binary),
                "extract-features",
                str(bundle),
                "--runtime-root",
                str(runtime),
                "--task",
                MANIFEST["task"],
                "--image",
                str(image_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        actual = json.loads(proc.stdout)
        _record_native(sample, actual)
        inputs = torch.from_numpy(np.asarray(gray, dtype=np.float32)[None, None] / 255.0)
        with torch.inference_mode():
            encoded = model.encoder(inputs)[0]
            scores = model.keypoint_decoder
            descriptors = model.descriptor_decoder
            logits = scores.conv_score_b(F.relu(scores.conv_score_a(encoded)))
            heatmap = F.pixel_shuffle(logits.softmax(1)[:, :-1], 8)[0].numpy()
            dense = F.normalize(
                descriptors.conv_descriptor_b(F.relu(descriptors.conv_descriptor_a(encoded))),
                p=2,
                dim=1,
            )[0].numpy()
        _compare_maps(sample, actual, gray.size, heatmap, dense)
