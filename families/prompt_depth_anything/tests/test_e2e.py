# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned checkpoint -> native depth task -> unchanged official no-prompt reference."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "prompt_depth_anything"
TASKS = frozenset({"monocular_depth"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    manifest, case = CASES[case_name]
    if not _selected(pytestconfig, case_name, manifest["name"]):
        pytest.skip("select prompt_depth_anything with an explicit E2E selector")
    import torch
    from PIL import Image
    from transformers import (
        PromptDepthAnythingForDepthEstimation,
        PromptDepthAnythingImageProcessor,
    )

    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_PROMPT_DEPTH_ANYTHING_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_prompt_depth_anything.so").is_file()
    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=Path(model_dir),
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            quantization=manifest.get("quantization"),
            tensor_parallel_size=manifest["tensor_parallel_size"],
        )
    )
    torch.set_num_threads(4)
    processor = PromptDepthAnythingImageProcessor.from_pretrained(model_dir)
    reference, loading = PromptDepthAnythingForDepthEstimation.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    assert not loading["missing_keys"]
    assert not loading["mismatched_keys"]
    reference.eval()
    generator = np.random.default_rng(451)
    # Preserve the published processor's aspect-ratio, size, and filter defaults.
    for side in (173, 756):
        source = generator.integers(0, 256, (side, side, 3), dtype=np.uint8)
        image = Image.fromarray(source)
        path = tmp_path / f"input-{side}.png"
        image.save(path)
        record_evidence("inputs", {"image": path})
        result = subprocess.run(
            [
                str(binary),
                "depth",
                str(bundle),
                "--runtime-root",
                str(runtime),
                "--image",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        actual = json.loads(result.stdout)
        assert actual["height"] == actual["width"] == side
        values = np.asarray(actual["depth"], dtype=np.float32).reshape(side, side)
        assert np.isfinite(values).all()
        inputs = processor(images=image, return_tensors="pt", input_data_format="channels_last")
        assert tuple(inputs["pixel_values"].shape) == (1, 3, 756, 756)
        with torch.inference_mode():
            outputs = reference(**inputs)
            expected = processor.post_process_depth_estimation(
                outputs, target_sizes=[(side, side)]
            )[0]["predicted_depth"].numpy()
        record_evidence("native", values)
        record_evidence("reference", expected)
        _compare(values, expected, case)


def _compare(values, expected, case):
    """fp32 cases match elementwise; reduced-precision cases bound correlation and error.

    ``min_correlation`` and ``max_normalized_rmse`` (RMSE over the reference depth range) are
    per case: reduced-precision engines are compared with the fp32 PyTorch model.
    """
    if "min_correlation" not in case:
        np.testing.assert_allclose(values, expected, atol=0.001, rtol=0.0001)
        return
    correlation = float(np.corrcoef(values.ravel(), expected.ravel())[0, 1])
    error = float(np.sqrt(np.mean((values - expected) ** 2)) / np.ptp(expected))
    record_evidence(
        "thresholds",
        {
            "correlation": correlation,
            "min_correlation": case["min_correlation"],
            "normalized_rmse": error,
            "max_normalized_rmse": case["max_normalized_rmse"],
        },
    )
    assert correlation >= case["min_correlation"], correlation
    assert error <= case["max_normalized_rmse"], error


def test_reduced_precision_bounds_reject_a_wrong_depth_map():
    rng = np.random.default_rng(0)
    expected = rng.random((16, 16)).astype(np.float32)
    case = {"min_correlation": 0.99, "max_normalized_rmse": 0.02}
    _compare(expected + 0.001, expected, case)
    with pytest.raises(AssertionError):
        _compare(rng.random((16, 16)).astype(np.float32), expected, case)
    with pytest.raises(AssertionError):
        _compare(expected * 1.2, expected, case)


def _selected(config, case_name, manifest_name):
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
        and (not models or bool(models & {FAMILY, case_name, manifest_name}))
        and (not cases or case_name in cases)
    )
