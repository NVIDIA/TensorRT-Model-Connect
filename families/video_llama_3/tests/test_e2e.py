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

FAMILY = "video_llama_3"
TASKS = frozenset({"image_to_spatial_features"})
MANIFEST = json.loads((Path(__file__).parent / "manifests/videollama3-2b.json").read_text())


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select video_llama_3 with an explicit E2E selector")
    import torch
    from PIL import Image
    from transformers import VideoLlama3Model, VideoLlama3ImageProcessor

    model_dir = os.environ.get("TRTMC_VIDEO_LLAMA_3_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_video_llama_3.so").is_file()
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
    processor = VideoLlama3ImageProcessor.from_pretrained(model_dir)
    reference, loading = VideoLlama3Model.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    assert not loading["missing_keys"]
    assert not loading["mismatched_keys"]
    reference = reference.eval()
    # CPU kernels can amplify FP32 rounding differences through the vision encoder.
    reference.vision_model.double()
    reference.projector.double()
    pixels = np.random.default_rng(461).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    atol, rtol = 0.001, 0.0001
    record_evidence("thresholds", {"atol": atol, "rtol": rtol})
    # Native-resolution single-canvas inputs preserve the published processor defaults.
    for index, source in enumerate((pixels, pixels[::-1].copy())):
        image = Image.fromarray(source)
        path = tmp_path / f"input-{index}.png"
        image.save(path)
        record_evidence("inputs", {"image": path, "fixture": index})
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
        inputs = processor(images=image, return_tensors="pt")
        assert tuple(inputs["pixel_values"].shape) == (256, 588)
        assert inputs["image_grid_thw"].tolist() == [[1, 16, 16]]
        assert inputs["image_merge_sizes"].tolist() == [1]
        with torch.inference_mode():
            expected = (
                reference.get_image_features(**inputs)
                .pooler_output[0]
                .reshape(1, 16, 16, 1536)
                .permute(0, 3, 1, 2)
            )
            expected = [expected]
        height = width = 224
        assert actual["processed_image_height"] == height
        assert actual["processed_image_width"] == width
        assert len(actual["maps"]) == len(expected) == 1
        for native, features in zip(actual["maps"], expected):
            features = features.numpy()[0]
            assert native["shape"] == list(features.shape)
            assert native["name"] == "image_features"
            assert native["axes"] == ["channel", "y", "x"]
            assert native["stride_y"] == native["stride_x"] == 14
            values = np.asarray(native["values"], dtype=np.float32).reshape(features.shape)
            record_evidence("native", {"fixture": index, "values": values})
            record_evidence("reference", {"fixture": index, "values": features})
            assert np.isfinite(values).all()
            np.testing.assert_allclose(
                values, features, atol=atol, rtol=rtol, err_msg=f"fixture: {index}"
            )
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
