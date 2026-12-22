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

FAMILY = "textnet"
TASKS = frozenset({"image_to_spatial_features"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


@pytest.mark.parametrize("case_name", list(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    manifest, case = CASES[case_name]
    if not _selected(pytestconfig, case_name):
        pytest.skip("select textnet with an explicit E2E selector")
    import torch
    from PIL import Image
    from transformers import TextNetBackbone, TextNetImageProcessor

    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_TEXTNET_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_textnet.so").is_file()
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
    processor = TextNetImageProcessor.from_pretrained(model_dir)
    reference = TextNetBackbone.from_pretrained(model_dir).eval()
    pixels = np.random.default_rng(527).integers(0, 256, (173, 211, 3), dtype=np.uint8)
    # Both orientations exercise distinct dynamic shapes, including rounding up
    # the long side to 800 rather than preserving the exact aspect ratio.
    for index, source in enumerate((pixels, pixels.transpose(1, 0, 2).copy())):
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
        with torch.inference_mode():
            expected = reference(**inputs).feature_maps
        height, width = inputs["pixel_values"].shape[-2:]
        assert actual["processed_image_height"] == height
        assert actual["processed_image_width"] == width
        assert len(actual["maps"]) == len(expected) == 4
        for stage, (native, features) in enumerate(zip(actual["maps"], expected), 1):
            features = features.numpy()[0]
            assert native["shape"] == list(features.shape)
            assert native["name"] == f"stage{stage}"
            assert native["axes"] == ["channel", "y", "x"]
            assert native["stride_y"] == native["stride_x"] == 2 ** (stage + 1)
            values = np.asarray(native["values"], dtype=np.float32).reshape(features.shape)
            assert np.isfinite(values).all()
            record_evidence("native", values)
            record_evidence("reference", features)
            if "max_relative_l2" in case:
                # 16-bit engines: bound the error of the whole map against its norm.
                error = np.linalg.norm(values - features) / np.linalg.norm(features)
                cosine = float(values.ravel() @ features.ravel()) / (
                    np.linalg.norm(values) * np.linalg.norm(features)
                )
                assert error <= case["max_relative_l2"], (stage, error)
                assert cosine >= case["min_cosine"], (stage, cosine)
            else:
                np.testing.assert_allclose(values, features, atol=0.001, rtol=0.0001)
        transform = actual["source_to_processed"]
        assert transform["scale_y"] == pytest.approx(height / source.shape[0])
        assert transform["scale_x"] == pytest.approx(width / source.shape[1])
        assert transform["offset_y"] == transform["offset_x"] == 0
        assert transform["coordinates"] == "image_edges"

    # Reject an image whose resized long side would exceed the engine profile.
    path = tmp_path / "overwide.png"
    Image.fromarray(np.zeros((10, 30, 3), dtype=np.uint8)).save(path)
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
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert "exceeds its engine profile" in result.stderr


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
