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

FAMILY = "pp_formulanet"
TASKS = frozenset({"image_to_spatial_features"})
MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text())
        for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
    )
}
CASES = [
    pytest.param(name, case["name"], id=case["name"])
    for name, manifest in MANIFESTS.items()
    for case in manifest["testcases"]
]


@pytest.mark.parametrize("manifest_name,case_name", CASES)
def test_official_checkpoint_e2e(pytestconfig, tmp_path, manifest_name, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select pp_formulanet with an explicit E2E selector")
    manifest = MANIFESTS[manifest_name]
    (case,) = [case for case in manifest["testcases"] if case["name"] == case_name]
    import torch
    from PIL import Image
    from transformers import PPFormulaNetForConditionalGeneration, PPFormulaNetImageProcessor

    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_PP_FORMULANET_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_pp_formulanet.so").is_file()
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
    processor = PPFormulaNetImageProcessor.from_pretrained(model_dir)
    reference, loading = PPFormulaNetForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    assert not loading["missing_keys"]
    assert not loading["mismatched_keys"]
    reference = reference.eval()
    pixels = np.random.default_rng(555).integers(0, 256, (768, 768, 3), dtype=np.uint8)
    # Native-resolution single-canvas inputs preserve the published processor defaults.
    for index, source in enumerate((pixels, pixels[::-1].copy())):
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
        # The supported images have full-canvas foreground bounds, so every
        # published preprocessing stage preserves this native-size canvas.
        inputs = processor(images=image, return_tensors="pt")
        assert tuple(inputs["pixel_values"].shape) == (1, 3, 768, 768)
        with torch.inference_mode():
            expected = (
                reference.model.encoder(inputs["pixel_values"])
                .pooler_output.reshape(1, 12, 12, 512)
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
            assert native["name"] == "formula_features"
            assert native["axes"] == ["channel", "y", "x"]
            assert native["stride_y"] == native["stride_x"] == 64
            values = np.asarray(native["values"], dtype=np.float32).reshape(features.shape)
            record_evidence("native", values)
            record_evidence("reference", features)
            assert np.isfinite(values).all()
            if "max_relative_error" not in case:
                np.testing.assert_allclose(values, features, atol=0.001, rtol=0.0001)
                continue
            # Reduced-precision engines: bound the whole-map error against the FP32 reference.
            native_flat, reference_flat = values.ravel(), features.ravel()
            relative = float(
                np.linalg.norm(native_flat - reference_flat) / np.linalg.norm(reference_flat)
            )
            cosine = float(
                native_flat
                @ reference_flat
                / (np.linalg.norm(native_flat) * np.linalg.norm(reference_flat))
            )
            record_evidence("comparison", {"relative": relative, "min_cosine": cosine})
            assert relative <= case["max_relative_error"]
            assert cosine >= case["min_cosine"]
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
