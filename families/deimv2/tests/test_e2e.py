# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete DINOv3 -> DEIMv2 -> focal detection through the public SDK."""
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageOps
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/deimv2-dinov3-x-coco-fp32.json").read_text())
MIN_IOU = 0.99
BOX_ATOL = 1.0
SCORE_ATOL = 0.005


def selected(config, case):
    names = set()
    for option in ("--e2e-model", "--e2e-testcase"):
        for raw in config.getoption(option) or []:
            names.update(value.strip() for value in raw.split(",") if value.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        names.update(line.strip() for line in Path(models_file).read_text().splitlines()
                     if line.strip() and not line.lstrip().startswith("#"))
    return (not names and os.environ.get("TRTMC_E2E") == "1") or bool(
        names & {MANIFEST["family"], MANIFEST["name"], case["name"]})


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_DEIMV2_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True))


@pytest.fixture(scope="module")
def bundle(checkpoint, tmp_path_factory):
    target = tmp_path_factory.mktemp("deimv2") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir=checkpoint, output_path=target, family=MANIFEST["family"],
            task=MANIFEST["task"], precision=MANIFEST["precision"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    return target


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from transformers import Deimv2ForObjectDetection, AutoImageProcessor
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model = Deimv2ForObjectDetection.from_pretrained(checkpoint, local_files_only=True,
        dtype="float32", attn_implementation="eager").cuda().eval()
    processor = AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    return model, processor


def iou(box, boxes):
    lo = np.maximum(box[:2], boxes[:, :2])
    hi = np.minimum(box[2:], boxes[:, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=1)
    area = np.maximum(box[2:] - box[:2], 0).prod()
    other = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
    return intersection / np.maximum(area + other - intersection, 1e-12)


def _assert_detection_parity(native, boxes, scores, labels, threshold):
    assert len(native) == len(boxes) and len(boxes) > 0
    scores = scores.astype(np.float64)
    candidates = []
    previous_score = 1.0
    for entry in native:
        box = np.asarray(entry["box"], dtype=np.float32)
        assert np.isfinite(box).all() and threshold < entry["score"] <= previous_score
        previous_score = entry["score"]
        admissible = (
            (labels == entry["class_id"])
            & (iou(box, boxes) >= MIN_IOU)
            & (np.abs(boxes - box) <= BOX_ATOL).all(axis=1)
            & (np.abs(scores - entry["score"]) <= SCORE_ATOL)
        )
        candidates.append(np.flatnonzero(admissible))

    owners = {}

    def assign(index, seen):
        for candidate in candidates[index]:
            if candidate in seen:
                continue
            seen.add(candidate)
            owner = owners.get(candidate)
            if owner is None or assign(owner, seen):
                owners[candidate] = index
                return True
        return False

    for index in range(len(native)):
        assert assign(index, set()), f"no one-to-one detection match within tolerance for native detection {index}"


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    if not selected(request.config, case):
        pytest.skip("real E2E requires an explicit selection")
    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundle")
    model, processor = request.getfixturevalue("reference")
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence("checkpoint", {"model_dir": str(directory), "hf_id": MANIFEST["hf_id"],
        "hf_revision": MANIFEST["hf_revision"]})
    image = Image.open(ROOT / case["image"]).convert("RGB")
    if case["mirror"]:
        image = ImageOps.mirror(image)
    raw = tmp_path / "image.u8"
    raw.write_bytes(np.asarray(image, dtype=np.uint8).tobytes())
    data = {"pixels_file": str(raw), "height": image.height, "width": image.width,
        "threshold": case["threshold"]}
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(data))
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime)
    command = [
        str(native_build / "test_deimv2_sdk_cpp"),
        str(target),
        str(runtime),
        str(source),
        str(destination),
    ]
    with evidence_stage("native"):
        subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
        actual = json.loads(destination.read_text())
    import torch
    with evidence_stage("reference"), torch.inference_mode():
        outputs = model(**processor(image, return_tensors="pt").to("cuda"))
        expected = processor.post_process_object_detection(outputs, threshold=case["threshold"],
            target_sizes=[(image.height, image.width)])[0]
        boxes, scores, labels = (expected[key].cpu().numpy() for key in ("boxes", "scores", "labels"))
    record_evidence("thresholds", {"box_iou": MIN_IOU, "box_absolute_error": BOX_ATOL,
        "score_absolute_error": SCORE_ATOL})
    with evidence_stage("compare"):
        assert actual["height"] == image.height and actual["width"] == image.width
        _assert_detection_parity(actual["boxes"], boxes, scores, labels, case["threshold"])
    record_evidence("native", actual)
    record_evidence("reference", {"boxes": boxes.tolist(), "scores": scores.tolist(), "labels": labels.tolist()})
    source.write_text(json.dumps(dict(data, threshold=1.5)))
    rejected = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert rejected.returncode != 0 and "score_threshold must lie" in rejected.stderr
