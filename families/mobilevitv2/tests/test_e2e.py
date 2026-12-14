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

FAMILY = "mobilevitv2"
TASKS = frozenset({"image_to_class_scores"})
MANIFEST = json.loads(
    (Path(__file__).parent / "manifests/mobilevitv2-1.0-imagenet1k-256.json").read_text()
)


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


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select mobilevitv2 with an explicit E2E selector")
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, MobileViTV2ForImageClassification

    record_evidence("inputs", {"manifest": MANIFEST, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_MOBILEVITV2_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_mobilevitv2.so").is_file()
    bundle = tmp_path / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=Path(model_dir),
            output_path=bundle,
            family=FAMILY,
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            tensor_parallel_size=int(MANIFEST["tensor_parallel_size"]),
        )
    )
    processor = AutoImageProcessor.from_pretrained(model_dir, use_fast=False)
    reference = MobileViTV2ForImageClassification.from_pretrained(model_dir).eval()
    torch.set_num_threads(4)

    # A nonsquare pattern exercises resizing, layout, and patch coordinates.
    rng = np.random.default_rng(535)
    pixels = rng.integers(0, 64, (173, 291, 3), dtype=np.uint16)
    yy, xx = np.indices(pixels.shape[:2])
    pixels[:, :, 0] += (xx * 191 // 290).astype(np.uint16)
    pixels[:, :, 1] += (yy * 191 // 172).astype(np.uint16)
    pixels[:, :, 2] += (((xx // 8 + yy // 8) % 2) * 128).astype(np.uint16)
    pixels = pixels.astype(np.uint8)
    for index, source in enumerate((pixels, pixels[:, ::-1].copy())):
        image = Image.fromarray(source)
        path = tmp_path / f"input-{index}.png"
        image.save(path)
        record_evidence("inputs", {"image": path})
        result = subprocess.run(
            [
                str(binary),
                "classify",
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
        with torch.inference_mode():
            expected = reference(**processor(images=image, return_tensors="pt")).logits.numpy()[0]
        record_evidence("reference", expected)
        native = np.asarray(actual["scores"], dtype=np.float32).reshape(expected.shape)
        record_evidence("native", native)
        assert np.isfinite(native).all()
        np.testing.assert_allclose(native, expected, atol=0.001, rtol=0.0001)
        assert actual["score_kind"] == "logit"
        assert actual["labels"] == [reference.config.id2label[i] for i in range(len(expected))]
        assert int(np.argmax(native)) == int(np.argmax(expected))
