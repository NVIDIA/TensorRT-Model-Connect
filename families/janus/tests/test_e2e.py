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

FAMILY = "janus"
TASKS = frozenset({"image_to_spatial_features"})
MANIFEST = json.loads((Path(__file__).parent / "manifests/janus-pro-1b.json").read_text())


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select janus with an explicit E2E selector")
    import torch
    from PIL import Image
    from transformers import JanusModel, JanusImageProcessor

    record_evidence("inputs", {"manifest": MANIFEST, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_JANUS_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_janus.so").is_file()
    bundle = tmp_path / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=Path(model_dir),
            output_path=bundle,
            family=FAMILY,
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        )
    )
    torch.set_num_threads(4)
    processor = JanusImageProcessor.from_pretrained(model_dir)
    reference, loading = JanusModel.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    assert not loading["missing_keys"]
    assert not loading["mismatched_keys"]
    reference = reference.eval()
    pixels = np.random.default_rng(469).integers(0, 256, (173, 211, 3), dtype=np.uint8)
    # Each source exercises the same fixed engine with a distinct letterbox transform.
    for index, source in enumerate(
        (pixels, pixels.transpose(1, 0, 2).copy(), pixels[:23, :].repeat(2, axis=1))
    ):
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
                MANIFEST["task"],
                "--image",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        actual = json.loads(result.stdout)
        inputs = processor(images=image, return_tensors="pt", input_data_format="channels_last")
        with torch.inference_mode():
            expected = (
                reference.get_image_features(**inputs)
                .pooler_output.reshape(1, 24, 24, 2048)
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
            assert native["stride_y"] == native["stride_x"] == 16
            values = np.asarray(native["values"], dtype=np.float32).reshape(features.shape)
            assert np.isfinite(values).all()
            record_evidence("native", values)
            record_evidence("reference", features)
            np.testing.assert_allclose(values, features, atol=0.003, rtol=0.0001)
        transform = actual["source_to_processed"]
        resized = [
            max(round(side * (384 / max(source.shape[:2]))), 14) for side in source.shape[:2]
        ]
        assert transform["scale_y"] == pytest.approx(resized[0] / source.shape[0])
        assert transform["scale_x"] == pytest.approx(resized[1] / source.shape[1])
        assert transform["offset_y"] == (384 - resized[0]) // 2
        assert transform["offset_x"] == (384 - resized[1]) // 2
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
