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

FAMILY = "rf_detr"
TASKS = frozenset({"image_to_spatial_features"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def _check_maps(values, features, case):
    """FP32 cases compare elementwise; reduced-precision cases bound cosine and max error."""
    if "min_cosine" not in case:
        np.testing.assert_allclose(values, features, atol=0.001, rtol=0.0001)
        return
    cosine = float(
        np.dot(values.ravel(), features.ravel())
        / (np.linalg.norm(values) * np.linalg.norm(features))
    )
    max_error = float(np.abs(values - features).max())
    print(f"{case['name']}: cosine {cosine:.6f} max_abs_error {max_error:.4f}")
    assert cosine >= case["min_cosine"], (cosine, case["min_cosine"])
    assert max_error <= case["max_abs_error"], (max_error, case["max_abs_error"])


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    manifest, case = CASES[case_name]
    if not _selected(pytestconfig, manifest, case_name):
        pytest.skip("select rf_detr with an explicit E2E selector")
    import torch
    from PIL import Image
    from transformers import RfDetrDinov2Config, RfDetrDinov2Backbone, RfDetrImageProcessor
    from safetensors.torch import load_file

    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_RF_DETR_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_rf_detr.so").is_file()
    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=Path(model_dir),
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            quantization=manifest.get("quantization"),
        )
    )
    torch.set_num_threads(4)
    processor = RfDetrImageProcessor.from_pretrained(model_dir)
    cfg = RfDetrDinov2Config(
        **json.loads((Path(model_dir) / "config.json").read_text())["backbone_config"]
    )
    cfg._attn_implementation = "eager"
    reference = RfDetrDinov2Backbone(cfg).eval()
    prefix = "backbone.0.encoder.encoder."
    weights = {
        k.removeprefix(prefix): v
        for k, v in load_file(str(Path(model_dir) / "model.safetensors")).items()
        if k.startswith(prefix)
    }
    reference.load_state_dict(weights, strict=True)
    pixels = np.random.default_rng(463).integers(0, 256, (560, 560, 3), dtype=np.uint8)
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
        inputs = processor(images=image, return_tensors="pt")
        assert tuple(inputs["pixel_values"].shape) == (1, 3, 560, 560)
        with torch.inference_mode():
            expected = reference(inputs["pixel_values"]).feature_maps
        height, width = inputs["pixel_values"].shape[-2:]
        assert actual["processed_image_height"] == height
        assert actual["processed_image_width"] == width
        assert len(actual["maps"]) == len(expected) == 4
        for stage, native, features in zip(cfg.out_indices, actual["maps"], expected):
            features = features.numpy()[0]
            assert native["shape"] == list(features.shape)
            assert native["name"] == f"stage{stage}"
            assert native["axes"] == ["channel", "y", "x"]
            assert native["stride_y"] == native["stride_x"] == 14
            values = np.asarray(native["values"], dtype=np.float32).reshape(features.shape)
            record_evidence("native", values)
            record_evidence("reference", features)
            assert np.isfinite(values).all()
            _check_maps(values, features, case)
        transform = actual["source_to_processed"]
        assert transform["scale_y"] == transform["scale_x"] == 1.0
        assert transform["offset_y"] == transform["offset_x"] == 0.0
        assert transform["coordinates"] == "image_edges"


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
