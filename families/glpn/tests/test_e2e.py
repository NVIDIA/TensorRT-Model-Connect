# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).parent
MANIFESTS = {
    manifest["testcases"][0]["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((ROOT / "manifests").glob("*.json"))
    )
}
HEIGHT, WIDTH = 96, 160
STRIDES = (4, 8, 16, 32)
CHANNELS = (64, 128, 320, 512)
# One test image, four maps on GB300: max absolute error 1.34e-5, max relative L2 1.55e-6.
# Substituting the JSON epsilon in the reference moves every map by >1.58e-3 / >1.03e-4.
# These are the FP32 bounds; a case may set its own ("max_abs_error", "max_relative_l2").
MAX_ABS = 2e-4
MAX_REL_L2 = 3e-5


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config

    def selected(option):
        return {value.strip() for group in config.getoption(option)
                for value in group.split(",") if value.strip()}

    models = selected("--e2e-model")
    if path := config.getoption("--e2e-models-file"):
        models.update(
            line for line in map(str.strip, Path(path).read_text(encoding="utf-8").splitlines())
            if line and not line.startswith("#")
        )
    cases = selected("--e2e-testcase")
    if unknown := {case for case in cases if case.startswith("glpn-")} - set(MANIFESTS):
        raise pytest.UsageError(f"Unknown GLPN testcase: {', '.join(sorted(unknown))}")
    precision = metafunc.function.trtmc_variant[0]
    params = []
    for case, manifest in MANIFESTS.items():
        if manifest["precision"] != precision:
            continue
        aliases = {case, manifest["name"], manifest["family"]}
        matches = (not models or bool(models & aliases)) and (not cases or case in cases)
        if not matches and (models & aliases and not cases):
            raise pytest.UsageError("The GLPN selectors matched no E2E case")
        marks = () if matches and (models or cases) else pytest.mark.skip(reason="select GLPN E2E explicitly")
        params.append(pytest.param(case, marks=marks))
    metafunc.parametrize("case_name", params)


def reference_features(root, image_path):
    import torch
    from transformers import GLPNForDepthEstimation, GLPNImageProcessor

    processor = GLPNImageProcessor.from_pretrained(root, local_files_only=True)
    model, loading = GLPNForDepthEstimation.from_pretrained(
        root, local_files_only=True, dtype=torch.float32, output_loading_info=True
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        assert not loading[key], loading[key]
    model.eval()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        with Image.open(image_path) as image, torch.inference_mode():
            inputs = processor(images=image, return_tensors="pt")
            assert tuple(inputs["pixel_values"].shape) == (1, 3, HEIGHT, WIDTH)
            hidden = model.glpn(**inputs, output_hidden_states=True).hidden_states
            return [feature[0].numpy() for feature in hidden]
    finally:
        torch.set_num_threads(threads)


def save_preview(path, array, low, high):
    pixels = np.rint(255 * np.clip((array - low) / (high - low), 0, 1)).astype(np.uint8)
    Image.fromarray(pixels).resize((WIDTH, HEIGHT), Image.Resampling.NEAREST).save(path)


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_e2e(case_name, tmp_path):
    run_case(case_name, tmp_path)


@pytest.mark.gpu
@covers_variant(precision="fp16")
def test_fp16_e2e(case_name, tmp_path):
    run_case(case_name, tmp_path)


def run_case(case_name, tmp_path):
    from huggingface_hub import snapshot_download

    manifest = MANIFESTS[case_name]
    case = manifest["testcases"][0]
    max_abs = case.get("max_abs_error", MAX_ABS)
    max_rel_l2 = case.get("max_relative_l2", MAX_REL_L2)
    root = Path(snapshot_download(manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True))
    image_path = tmp_path / "vehicle.png"
    with Image.open(ROOT / "data/vehicle.jpg") as image:
        image.convert("RGB").resize((WIDTH + 7, HEIGHT + 3), Image.Resampling.BILINEAR).save(image_path)
    record_evidence("inputs", {"image": image_path})
    record_evidence("manifest", manifest)

    with evidence_stage("reference"):
        reference = reference_features(root, image_path)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(
            model_dir=root, output_path=bundle, family="glpn", task=manifest["task"],
            precision=manifest["precision"], tensor_parallel_size=manifest["tensor_parallel_size"],
            image_height=HEIGHT, image_width=WIDTH,
        ))
    with evidence_stage("native"):
        command = [
            os.environ["TRTMC_BINARY"], "extract-features", str(bundle), "--runtime-root",
            os.environ["TRTMC_RUNTIME_ROOT"], "--task", manifest["task"], "--image", str(image_path),
        ]
        record_evidence("commands", {"argv": command})
        run = subprocess.run(command, capture_output=True, text=True, timeout=180, check=True)
        native = json.loads(run.stdout)

    assert native["task"] == manifest["task"]
    assert (native["processed_image_height"], native["processed_image_width"]) == (HEIGHT, WIDTH)
    transform = native["source_to_processed"]
    assert transform["scale_x"] == pytest.approx(WIDTH / (WIDTH + 7))
    assert transform["scale_y"] == pytest.approx(HEIGHT / (HEIGHT + 3))
    assert transform["offset_x"] == transform["offset_y"] == 0
    assert len(native["maps"]) == len(reference) == len(STRIDES)

    native_previews = {}
    reference_previews = {}
    with evidence_stage("compare"):
        for index, (returned, expected, stride, channels) in enumerate(
            zip(native["maps"], reference, STRIDES, CHANNELS, strict=True), start=1
        ):
            name = f"stage_{index}"
            shape = (channels, HEIGHT // stride, WIDTH // stride)
            assert returned["name"] == name and returned["axes"] == ["channel", "y", "x"]
            assert returned["stride_y"] == returned["stride_x"] == stride
            assert tuple(returned["shape"]) == expected.shape == shape
            actual = np.asarray(returned["values"], dtype=np.float32).reshape(shape)
            assert np.isfinite(actual).all() and np.isfinite(expected).all()
            delta = actual.astype(np.float64) - expected
            abs_error = float(np.max(np.abs(delta)))
            norm = float(np.linalg.norm(expected.astype(np.float64)))
            assert norm > 0
            rel_l2 = float(np.linalg.norm(delta) / norm)
            actual_path = tmp_path / f"native-{name}.npy"
            expected_path = tmp_path / f"reference-{name}.npy"
            np.save(actual_path, actual)
            np.save(expected_path, expected)
            checks = [
                {"name": metric, "label": label, "scope": "independent_reference",
                 "actual": value, "operator": "<=", "expected": maximum, "passed": value <= maximum}
                for metric, label, value, maximum in (
                    ("max_abs_error", "Maximum absolute error", abs_error, max_abs),
                    ("relative_l2", "Relative L2", rel_l2, max_rel_l2),
                )
            ]
            record_evidence("reference_comparison", {
                "label": f"Stage {index} spatial features",
                "scope": "independent_reference",
                "enforced": True,
                "native": actual_path,
                "reference": expected_path,
                "checks": checks,
            })
            print(f"GLPN {case_name} {name}: max absolute error {abs_error:.3g}, relative L2 {rel_l2:.3g}")
            assert abs_error <= max_abs, (name, abs_error)
            assert rel_l2 <= max_rel_l2, (name, rel_l2)

            low, high = np.quantile(expected[0], (0.02, 0.98))
            assert high > low
            native_preview = tmp_path / f"native-{name}-channel-0.png"
            reference_preview = tmp_path / f"reference-{name}-channel-0.png"
            save_preview(native_preview, actual[0], low, high)
            save_preview(reference_preview, expected[0], low, high)
            native_previews[name] = native_preview
            reference_previews[name] = reference_preview

    record_evidence("native", native_previews)
    record_evidence("reference", reference_previews)
