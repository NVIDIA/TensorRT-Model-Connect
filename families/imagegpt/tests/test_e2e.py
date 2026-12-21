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
from tools.e2e_evidence import record_allclose_comparison, record_evidence

FAMILY = "imagegpt"
TASKS = frozenset({"image_to_token_features"})
MANIFEST = json.loads((Path(__file__).parent / "manifests/imagegpt-small.json").read_text())


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select imagegpt with an explicit E2E selector")
    record_evidence("inputs", {"manifest": MANIFEST})
    import torch
    from PIL import Image
    from transformers import ImageGPTImageProcessor, ImageGPTModel

    model_dir = os.environ.get("TRTMC_IMAGEGPT_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_imagegpt.so").is_file()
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
    processor = ImageGPTImageProcessor.from_pretrained(model_dir)
    reference = ImageGPTModel.from_pretrained(model_dir).eval()
    pixels = np.random.default_rng(509).integers(0, 256, (73, 91, 3), dtype=np.uint8)
    for index, source in enumerate((pixels, pixels[:, ::-1].copy())):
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
        record_evidence("native", {
            "features": actual.get("last_hidden_state"), "shape": actual.get("last_hidden_state_shape"),
            "grid_shape": actual.get("grid_shape"),
        })
        with torch.inference_mode():
            expected = reference(
                **processor(images=image, return_tensors="pt"), use_cache=False
            ).last_hidden_state.numpy()[0]
        record_evidence("reference", {"features": expected})
        assert actual["last_hidden_state_shape"] == [1, *expected.shape] == [1, 1024, 512]
        values = np.asarray(actual["last_hidden_state"], dtype=np.float32).reshape(expected.shape)
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values, expected, atol=0.001, rtol=0.0001)
        record_allclose_comparison(
            f"Token features for image {index}", values, expected, atol=0.001, rtol=0.0001
        )
        assert actual["grid_shape"] == [32, 32]
        assert len(actual["tokens"]) == 1024
        for slot, token in enumerate(actual["tokens"]):
            row, column = divmod(slot, 32)
            assert token["role"] == "patch"
            assert token["grid_row"] == row and token["grid_column"] == column
            assert token["source_normalized_box"] == pytest.approx(
                [column / 32, row / 32, (column + 1) / 32, (row + 1) / 32]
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
