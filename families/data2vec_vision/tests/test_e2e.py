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

FAMILY = "data2vec_vision"
TASKS = frozenset({"image_to_token_features"})
MANIFEST = json.loads((Path(__file__).parent / "manifests/data2vec-vision-base.json").read_text())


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
        pytest.skip("select data2vec_vision with an explicit E2E selector")
    from tools.e2e_evidence import evidence_stage, record_evidence

    record_evidence("inputs", {"manifest": MANIFEST, "case_name": case_name})
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, Data2VecVisionModel

    model_dir = os.environ.get("TRTMC_DATA2VEC_VISION_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_data2vec_vision.so").is_file()
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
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
    reference = Data2VecVisionModel.from_pretrained(model_dir).eval()
    torch.set_num_threads(4)

    # A nonsquare pattern exercises resizing, layout, and patch coordinates.
    rng = np.random.default_rng(541)
    pixels = rng.integers(0, 256, (173, 291, 3), dtype=np.uint8)
    for index, source in enumerate((pixels, pixels[:, ::-1].copy())):
        image = Image.fromarray(source)
        path = tmp_path / f"input-{index}.png"
        image.save(path)
        record_evidence("inputs", {"image": path})
        with evidence_stage("native"):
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
            record_evidence("native", actual)
        with evidence_stage("reference"):
            with torch.inference_mode():
                expected = reference(
                    **processor(images=image, return_tensors="pt")
                ).last_hidden_state.numpy()
            record_evidence("reference", expected)
        with evidence_stage("compare"):
            assert actual["last_hidden_state_shape"] == list(expected.shape)
            native = np.asarray(actual["last_hidden_state"], dtype=np.float32).reshape(expected.shape)
            assert np.isfinite(native).all()
            np.testing.assert_allclose(native, expected, atol=0.001, rtol=0.0001)
            tokens = actual["tokens"]
            assert len(tokens) == 197 and tokens[0]["role"] == "class"
            for position, token in enumerate(tokens[1:]):
                row, column = divmod(position, 14)
                assert token["role"] == "patch"
                assert (token["grid_row"], token["grid_column"]) == (row, column)
                np.testing.assert_allclose(
                    token["source_normalized_box"],
                    [column / 14, row / 14, (column + 1) / 14, (row + 1) / 14],
                    atol=1e-7,
                )
