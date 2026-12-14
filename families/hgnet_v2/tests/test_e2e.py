# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/hgnet-v2-b4-fp32.json").read_text(encoding="utf-8"))
CASE = MANIFEST["testcases"][0]["name"]
ALIASES = {CASE, MANIFEST["name"], MANIFEST["family"]}
HEIGHT = WIDTH = 640
SOURCE_HEIGHT, SOURCE_WIDTH = 743, 517
STRIDES = (8, 16, 32)
CHANNELS = (512, 1024, 2048)
# One asymmetric RGB image, three stages, two healthy builds on GB300 with
# TensorRT 11.5.0.63: max abs 0.001519 and max relative L2 6.36e-6.
# Nearest instead of bilinear gave at least 6.27 abs / 0.125 rel L2. A batch
# normalization epsilon of 1e-4 gave at least 0.497 abs / 0.021 rel L2.
MAX_ABS = 0.006
MAX_REL_L2 = 3e-5


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config

    def selected(option):
        return {
            value.strip()
            for group in config.getoption(option)
            for value in group.split(",")
            if value.strip()
        }

    models = selected("--e2e-model")
    if path := config.getoption("--e2e-models-file"):
        models.update(
            line
            for line in map(str.strip, Path(path).read_text(encoding="utf-8").splitlines())
            if line and not line.startswith("#")
        )
    cases = selected("--e2e-testcase")
    if unknown := {case for case in cases if case.startswith("hgnet-v2-")} - {CASE}:
        raise pytest.UsageError(f"Unknown HGNetV2 testcase: {', '.join(sorted(unknown))}")
    matches = (not models or bool(models & ALIASES)) and (not cases or CASE in cases)
    if not matches and (models & ALIASES or CASE in cases):
        raise pytest.UsageError("The HGNetV2 selectors matched no E2E case")
    marks = (
        ()
        if matches and (models or cases)
        else pytest.mark.skip(reason="select HGNetV2 E2E explicitly")
    )
    metafunc.parametrize("case_name", [pytest.param(CASE, marks=marks)])


def reference_features(root, image_path):
    import torch
    from transformers import HGNetV2Backbone, RTDetrImageProcessor

    processor = RTDetrImageProcessor.from_pretrained(root, local_files_only=True)
    model, loading = HGNetV2Backbone.from_pretrained(
        root, local_files_only=True, dtype=torch.float32, output_loading_info=True
    )
    # This checkpoint omits the training-only BatchNorm counters.
    assert all(
        name.endswith(".normalization.num_batches_tracked") for name in loading["missing_keys"]
    )
    for key in ("unexpected_keys", "mismatched_keys", "error_msgs"):
        assert not loading[key], loading[key]
    model.eval()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        with Image.open(image_path) as image, torch.inference_mode():
            inputs = processor(images=image, return_tensors="pt")
            assert tuple(inputs["pixel_values"].shape) == (1, 3, HEIGHT, WIDTH)
            features = model(pixel_values=inputs["pixel_values"]).feature_maps
            return [feature[0].numpy() for feature in features]
    finally:
        torch.set_num_threads(threads)


def save_preview(path, array, low, high):
    pixels = np.rint(255 * np.clip((array - low) / (high - low), 0, 1)).astype(np.uint8)
    Image.fromarray(pixels).resize((WIDTH, HEIGHT), Image.Resampling.NEAREST).save(path)


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_e2e(case_name, tmp_path):
    from huggingface_hub import snapshot_download

    assert case_name == CASE
    root = Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    image_path = tmp_path / "asymmetric-shapes.png"
    image = Image.new("RGB", (SOURCE_WIDTH, SOURCE_HEIGHT), (232, 223, 205))
    draw = ImageDraw.Draw(image)
    draw.ellipse((30, 48, 212, 246), fill=(208, 41, 36))
    draw.rectangle((278, 137, 461, 462), fill=(18, 94, 173))
    draw.polygon(((128, 363), (32, 679), (373, 608)), fill=(34, 152, 82))
    image.save(image_path)
    record_evidence("inputs", {"image": image_path})
    record_evidence("manifest", MANIFEST)

    with evidence_stage("reference"):
        reference = reference_features(root, image_path)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=root,
                output_path=bundle,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
                image_height=HEIGHT,
                image_width=WIDTH,
            )
        )
    with evidence_stage("native"):
        command = [
            os.environ["TRTMC_BINARY"],
            "extract-features",
            str(bundle),
            "--runtime-root",
            os.environ["TRTMC_RUNTIME_ROOT"],
            "--task",
            MANIFEST["task"],
            "--image",
            str(image_path),
        ]
        record_evidence("commands", {"argv": command})
        run = subprocess.run(command, capture_output=True, text=True, timeout=180, check=True)
        native = json.loads(run.stdout)

    assert native["task"] == MANIFEST["task"]
    assert (native["processed_image_height"], native["processed_image_width"]) == (HEIGHT, WIDTH)
    transform = native["source_to_processed"]
    assert transform["scale_x"] == pytest.approx(WIDTH / SOURCE_WIDTH)
    assert transform["scale_y"] == pytest.approx(HEIGHT / SOURCE_HEIGHT)
    assert transform["offset_x"] == transform["offset_y"] == 0
    assert len(native["maps"]) == len(reference) == len(STRIDES)

    native_previews = {}
    reference_previews = {}
    with evidence_stage("compare"):
        for index, (returned, expected, stride, channels) in enumerate(
            zip(native["maps"], reference, STRIDES, CHANNELS, strict=True), start=2
        ):
            name = f"stage{index}"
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
                {
                    "name": metric,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": value,
                    "operator": "<=",
                    "expected": maximum,
                    "passed": value <= maximum,
                }
                for metric, label, value, maximum in (
                    ("max_abs_error", "Maximum absolute error", abs_error, MAX_ABS),
                    ("relative_l2", "Relative L2", rel_l2, MAX_REL_L2),
                )
            ]
            record_evidence(
                "reference_comparison",
                {
                    "label": f"Stage {index} spatial features",
                    "scope": "independent_reference",
                    "enforced": True,
                    "native": actual_path,
                    "reference": expected_path,
                    "checks": checks,
                },
            )
            assert abs_error <= MAX_ABS, (name, abs_error)
            assert rel_l2 <= MAX_REL_L2, (name, rel_l2)

            native_energy = np.mean(np.abs(actual), axis=0)
            reference_energy = np.mean(np.abs(expected), axis=0)
            low, high = np.quantile(reference_energy, (0.02, 0.98))
            assert high > low
            native_preview = tmp_path / f"native-{name}-mean-activation.png"
            reference_preview = tmp_path / f"reference-{name}-mean-activation.png"
            save_preview(native_preview, native_energy, low, high)
            save_preview(reference_preview, reference_energy, low, high)
            native_previews[name] = native_preview
            reference_previews[name] = reference_preview

    record_evidence("native", native_previews)
    record_evidence("reference", reference_previews)
    record_evidence(
        "views",
        [
            {"title": "Input fed to both runtimes", "image": image_path},
            *[
                {
                    "title": f"{name} mean absolute activation, shared reference color scale",
                    "image": preview,
                }
                for name in native_previews
                for preview in (native_previews[name], reference_previews[name])
            ],
        ],
    )
