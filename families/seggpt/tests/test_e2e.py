# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare a native exemplar-conditioned segmentation with Transformers."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
UNMATCHED = "__unmatched_seggpt_testcase__"


def _values(raw):
    return {item.strip() for value in raw or [] for item in value.split(",") if item.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _values(config.getoption("--e2e-model"))
    file = config.getoption("--e2e-models-file")
    if file:
        models |= {
            line.strip()
            for line in Path(file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    cases = _values(config.getoption("--e2e-testcase"))
    own_names = {"seggpt", *CASES}
    owns_model = bool(models & own_names)
    matches = [
        name
        for name in sorted(CASES)
        if (not models or "seggpt" in models or name in models) and (not cases or name in cases)
    ]
    if owns_model and models <= own_names and not matches:
        raise pytest.UsageError(f"SegGPT E2E selection matches no testcase: {sorted(cases)}")
    if not models and not cases:
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="select a real SegGPT E2E case"))
            for name in sorted(CASES)
        ]
    elif matches and (not models or owns_model):
        selected = matches
    elif cases and (not models or owns_model or cases & set(CASES)):
        selected = [UNMATCHED]
    else:
        selected = []
    metafunc.parametrize("case_name", selected)


def _verify_unmatched_testcase(request):
    requested = _values(request.config.getoption("--e2e-testcase"))
    for item in request.session.items:
        name = getattr(item, "originalname", "") or ""
        callspec = getattr(item, "callspec", None)
        if "e2e" in name and callspec and callspec.params.get("case_name") in requested:
            pytest.skip("the selected testcase belongs to another collected family")
    pytest.fail(f"--e2e-testcase {sorted(requested)} matches no collected E2E case")


def _scene(directory, name, center_x, center_y, radius):
    from PIL import Image

    # A small generated scene with two differently colored, shaded objects.
    # The provided exemplar mask selects the red object and excludes the blue distractor.
    height, width = 252, 338
    y, x = np.ogrid[:height, :width]
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:] = np.round(215 - y[:, :, None] * 0.23).astype(np.uint8)
    target = np.zeros((height, width), dtype=np.uint8)
    for cx, cy, r, color in (
        (width - center_x, height - center_y, radius * 0.8, (35, 85, 235)),
        (center_x, center_y, radius, (235, 45, 35)),
    ):
        squared = ((x - cx) / r) ** 2 + ((y - cy) / r) ** 2
        inside = squared <= 1
        light = np.sqrt(np.maximum(0, 1 - squared)) * 0.42 + 0.58
        rgb[inside] = np.round(light[inside, None] * color).astype(np.uint8)
        if color[0] > color[2]:
            target[inside] = 1
    image_path = directory / f"{name}.png"
    mask_path = directory / f"{name}-labels.png"
    Image.fromarray(rgb).save(image_path)
    # Indexed colors leave class IDs in the actual PNG while giving the report a visible mask.
    mask = Image.frombytes("P", (width, height), target.tobytes())
    mask.putpalette([0, 0, 0, 255, 255, 255] + [0] * (256 * 3 - 6))
    mask.save(mask_path)
    return image_path, mask_path


def _native_paths():
    root = os.environ.get("TRTMC_RUNTIME_ROOT")
    build_dir = os.environ.get("TRTMC_NATIVE_BUILD_DIR", root)
    assert root and build_dir, "SegGPT E2E requires its native build and runtime root"
    consumer = Path(build_dir) / "test_seggpt_sdk_cpp"
    assert consumer.is_file(), f"missing SegGPT SDK consumer: {consumer}"
    return root, consumer


def _run_native(bundle, target, exemplar, exemplar_mask, directory):
    root, consumer = _native_paths()
    raw_target = directory / "target.rgb"
    raw_exemplar = directory / "exemplar.rgb"
    raw_mask = directory / "exemplar.i32"
    output = directory / "native.i32"
    target.tofile(raw_target)
    exemplar.tofile(raw_exemplar)
    exemplar_mask.astype(np.int32).tofile(raw_mask)
    subprocess.run(
        [
            str(consumer),
            str(bundle),
            root,
            str(raw_target),
            *map(str, target.shape[:2]),
            str(raw_exemplar),
            *map(str, exemplar.shape[:2]),
            str(raw_mask),
            str(output),
        ],
        check=True,
        timeout=180,
    )
    return np.fromfile(output, dtype=np.int32).reshape(target.shape[:2])


def _run_reference(model_dir, image, exemplar, mask):
    import torch
    from transformers import SegGptForImageSegmentation, SegGptImageProcessor

    processor = SegGptImageProcessor.from_pretrained(model_dir, local_files_only=True)
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = (
            SegGptForImageSegmentation.from_pretrained(
                model_dir,
                dtype=torch.float32,
                local_files_only=True,
            )
            .eval()
            .cuda()
        )
        inputs = processor(
            images=image,
            prompt_images=exemplar,
            prompt_masks=mask,
            num_labels=1,
            return_tensors="pt",
        ).to("cuda")
        with torch.inference_mode():
            output = model(**inputs, embedding_type="semantic")
            result = processor.post_process_semantic_segmentation(
                output,
                target_sizes=[image.shape[:2]],
                num_labels=1,
            )[0]
        return result.cpu().numpy()
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


def _intersection_over_union(left, right):
    union = np.count_nonzero(left | right)
    assert union, "foreground must exist"
    return np.count_nonzero(left & right) / union


def _overlay(image, mask, path):
    from PIL import Image

    rgb = image.copy()
    foreground = mask == 1
    rgb[foreground] = (0.55 * rgb[foreground] + 0.45 * np.array([43, 237, 145])).astype(np.uint8)
    Image.fromarray(rgb).save(path)
    return path


@pytest.mark.e2e
def test_checkpoint_e2e(case_name, tmp_path, request):
    from huggingface_hub import snapshot_download
    from PIL import Image

    if case_name == UNMATCHED:
        _verify_unmatched_testcase(request)
    manifest, _ = CASES[case_name]
    target_path, truth_path = _scene(tmp_path, "target", 224, 119, 60)
    exemplar_path, mask_path = _scene(tmp_path, "exemplar", 92, 129, 62)
    target = np.array(Image.open(target_path))
    exemplar = np.array(Image.open(exemplar_path))
    mask = np.array(Image.open(mask_path))
    truth = np.array(Image.open(truth_path)) == 1
    record_evidence(
        "inputs",
        {
            "manifest": manifest,
            "image": target_path,
            "exemplar": exemplar_path,
            "exemplar_mask": mask_path,
        },
    )

    model_dir = Path(
        snapshot_download(
            manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    )
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family="seggpt",
                task=manifest["task"],
                precision=manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )
    with evidence_stage("native"):
        native = _run_native(bundle, target, exemplar, mask, tmp_path)
    with evidence_stage("reference"):
        reference = _run_reference(model_dir, target, exemplar, mask)
    assert native.shape == reference.shape == truth.shape
    assert set(np.unique(native)) == set(np.unique(reference)) == {0, 1}
    native_preview = _overlay(target, native, tmp_path / "native.png")
    reference_preview = _overlay(target, reference, tmp_path / "reference.png")
    record_evidence("native", {"image": native_preview})
    record_evidence("reference", {"image": reference_preview})
    foreground_iou = _intersection_over_union(native == 1, reference == 1)
    # Measured 0.9999 to 1.0 for the fp32 and the fp16 build (B200 and B300, TensorRT 11.5).
    minimum_iou = 0.995
    record_evidence(
        "reference_comparison",
        {
            "label": "SegGPT exemplar-conditioned foreground",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_preview,
            "reference": reference_preview,
            "checks": [
                {
                    "name": "iou",
                    "label": "Native versus Transformers foreground IoU",
                    "scope": "independent_reference",
                    "actual": foreground_iou,
                    "operator": ">=",
                    "expected": minimum_iou,
                    "passed": foreground_iou >= minimum_iou,
                }
            ],
        },
    )
    assert foreground_iou >= minimum_iou
    # A parity pass alone does not establish that either output follows the visual prompt.
    assert _intersection_over_union(reference == 1, truth) >= 0.65
    assert _intersection_over_union(native == 1, truth) >= 0.65


def test_combined_model_filter_can_select_another_familys_case():
    from types import SimpleNamespace

    options = {
        "--e2e-model": ["seggpt,another_family"],
        "--e2e-models-file": None,
        "--e2e-testcase": ["another_family_case"],
    }
    parameters = {}
    meta = SimpleNamespace(
        fixturenames=("case_name",),
        config=SimpleNamespace(getoption=options.__getitem__),
        parametrize=parameters.__setitem__,
    )
    pytest_generate_tests(meta)
    assert parameters["case_name"] == [UNMATCHED]
