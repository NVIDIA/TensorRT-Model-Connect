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

FAMILY = "mlcd"
TASKS = frozenset({"image_to_pooled_features"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]


def _cases(precision, quantization=None):
    """Testcase names of every manifest built at this precision and quantization."""
    return [
        case["name"]
        for manifest in MANIFESTS
        if manifest["precision"] == precision and manifest.get("quantization") == quantization
        for case in manifest["testcases"]
    ]


def _find_case(case_name):
    """``(manifest, testcase)`` that declares this testcase name."""
    return next(
        (manifest, case)
        for manifest in MANIFESTS
        for case in manifest["testcases"]
        if case["name"] == case_name
    )


def _selected(config, manifest, case_name):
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
        and (not models or bool(models & {FAMILY, manifest["name"], case_name}))
        and (not cases or case_name in cases)
    )


@covers_variant(precision="fp32")
@pytest.mark.parametrize("case_name", _cases("fp32"))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    _check_case(pytestconfig, tmp_path, case_name)


@covers_variant(precision="fp16")
@pytest.mark.parametrize("case_name", _cases("fp16"))
def test_official_checkpoint_fp16_e2e(pytestconfig, tmp_path, case_name):
    _check_case(pytestconfig, tmp_path, case_name)


@covers_variant(precision="fp16", quantization="fp8")
@pytest.mark.parametrize("case_name", _cases("fp16", "fp8"))
def test_official_checkpoint_fp8_e2e(pytestconfig, tmp_path, case_name):
    _check_case(pytestconfig, tmp_path, case_name)


def _check_case(pytestconfig, tmp_path, case_name):
    manifest, case = _find_case(case_name)
    if not _selected(pytestconfig, manifest, case_name):
        pytest.skip("select mlcd with an explicit E2E selector")
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, MLCDVisionModel

    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_MLCD_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_mlcd.so").is_file()
    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=Path(model_dir),
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            quantization=manifest.get("quantization"),
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
        )
    )
    processor = AutoImageProcessor.from_pretrained(model_dir, use_fast=False)
    reference = MLCDVisionModel.from_pretrained(model_dir).eval()
    torch.set_num_threads(4)

    # A nonsquare pattern exercises resizing, layout, and patch coordinates.
    rng = np.random.default_rng(471)
    pixels = rng.integers(0, 256, (173, 291, 3), dtype=np.uint8)
    for index, source in enumerate((pixels, pixels[:, ::-1].copy())):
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
        with torch.inference_mode():
            expected = reference(
                **processor(images=image, return_tensors="pt")
            ).pooler_output.numpy()[0]
        record_evidence("reference", expected)
        native = np.asarray(actual["values"], dtype=np.float32).reshape(expected.shape)
        record_evidence("native", native)
        assert np.isfinite(native).all()
        if "min_cosine" in case:
            # A 16-bit or quantized engine is gated by direction and size of its error.
            n, r = native.astype(np.float64), expected.astype(np.float64)
            cosine = float(n @ r / (np.linalg.norm(n) * np.linalg.norm(r)))
            relative_l2 = float(np.linalg.norm(n - r) / np.linalg.norm(r))
            record_evidence("metrics", {"cosine": cosine, "relative_l2": relative_l2})
            assert cosine >= case["min_cosine"], f"{case_name}: cosine {cosine}"
            assert relative_l2 <= case["max_relative_l2"], f"{case_name}: relative L2 {relative_l2}"
        else:
            np.testing.assert_allclose(native, expected, atol=0.001, rtol=0.0001)
        assert actual["pooling"] == "cls"
        assert actual["normalization"] == "layer_norm"
