# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and official-reference E2E for mm_grounding_dino."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from families.mm_grounding_dino.reference.checkpoint import restore_decoder_heads
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, record_evidence

FAMILY = "mm_grounding_dino"
TASKS = frozenset({"image_text_to_boxes"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            (
                line.strip()
                for line in Path(models_file).read_text(encoding="utf-8").splitlines()
                if line.strip() and (not line.lstrip().startswith("#"))
            )
        )
    testcase_filters = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    if not model_filters and (not testcase_filters):
        return (sorted(CASES), False)
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or (manifest["name"] in model_filters)
        )
        testcase_match = not testcase_filters or name in testcase_filters
        if model_match and testcase_match:
            selected.append(name)
    local_collection = all(
        Path(arg.split("::", 1)[0]).resolve().is_relative_to(TEST_ROOT) for arg in config.args
    )
    own_names = {FAMILY, *CASES, *(manifest["name"] for _, manifest, _ in CASES.values())}
    if not selected and (local_collection or own_names & model_filters):
        raise pytest.UsageError(f"No {FAMILY} testcase matched the explicit E2E selectors")
    return (sorted(selected), True)


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        names, enabled = _selected_cases(metafunc.config)
        parameters = names
        if not enabled:
            parameters = [
                pytest.param(
                    name,
                    marks=pytest.mark.skip(
                        reason="direct E2E requires one of the three explicit E2E selectors"
                    ),
                )
                for name in names
            ]
        metafunc.parametrize("case_name", parameters, ids=names)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _model_dir(manifest: dict) -> tuple[Path, dict]:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        directory = _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
        return directory, {"source": "local_override", "directory": str(directory), "revision": "unverified"}
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest.get("hf_revision"), local_files_only=True
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot), {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]}


def _runtime() -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= 1, f"selected {FAMILY} E2E requires one GPU"
    return (binary, runtime_root)


def _build(model_dir: Path, bundle: Path, manifest: dict) -> None:
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            max_sequence_length=manifest.get("max_sequence_length"),
            image_height=manifest.get("image_height"),
            image_width=manifest.get("image_width"),
            video_num_frames=manifest.get("video_num_frames"),
            max_batch_size=int(manifest.get("max_batch_size", 1)),
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
            quantization=manifest.get("quantization"),
            fp32_layers=tuple((int(layer) for layer in manifest.get("fp32_layers", ()))),
        )
    )


def _run_json(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    case: dict,
    command: str,
    *arguments: str,
) -> dict:
    invocation = [
        str(binary),
        command,
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        *arguments,
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        (value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value)
    )
    completed = subprocess.run(
        invocation,
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=int(case.get("runtime_timeout_s", 3600)),
    )
    payloads = []
    for line in completed.stdout.splitlines():
        start = line.find("{")
        if start >= 0:
            try:
                payloads.append(json.loads(line[start:]))
            except json.JSONDecodeError:
                pass
    assert payloads, f"native {command} returned no JSON: {completed.stdout[-1000:]}"
    assert all((payload == payloads[0] for payload in payloads))
    return payloads[0]


def _asset(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = TEST_ROOT / path
    assert path.is_file(), f"selected {FAMILY} E2E asset does not exist: {path}"
    return path

def _native(binary: Path, runtime_root: Path, bundle: Path, case: dict, image: Path) -> dict:
    return _run_json(
        binary,
        runtime_root,
        bundle,
        case,
        "detect",
        "--image",
        str(image),
        "--prompt",
        str(case["prompt"]),
        "--set",
        f"box_threshold={float(case['box_threshold'])}",
        "--set",
        f"text_threshold={float(case['text_threshold'])}",
    )


def _prepare_image(source: Path, output: Path, manifest: dict) -> None:
    from PIL import Image

    with Image.open(source) as image:
        image.convert("RGB").resize(
            (manifest["image_width"], manifest["image_height"]), Image.Resampling.BILINEAR
        ).save(output)


def _official_reference(model_dir: Path, image_path: Path, case: dict) -> list[dict]:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, MMGroundingDinoForObjectDetection

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = MMGroundingDinoForObjectDetection.from_pretrained(
        str(model_dir), local_files_only=True
    )
    restore_decoder_heads(model, model_dir)
    model.eval().to("cuda")
    model.config.disable_custom_kernels = True
    encoding = processor(
        images=image, text=str(case["prompt"]), return_tensors="pt", do_resize=False
    ).to("cuda")
    with torch.inference_mode(), torch.backends.cudnn.flags(allow_tf32=False):
        outputs = model(**encoding)
    results = processor.post_process_grounded_object_detection(
        outputs,
        encoding["input_ids"],
        threshold=float(case["box_threshold"]),
        text_threshold=float(case["text_threshold"]),
        target_sizes=[(image.height, image.width)],
    )[0]
    return [
        {
            "score": float(score),
            "label": str(label),
            "box": [float(value) for value in box.tolist()],
        }
        for score, label, box in zip(results["scores"], results["text_labels"], results["boxes"])
    ]


def _box_iou(left: list[float], right: list[float]) -> float:
    inter_x1 = max(left[0], right[0])
    inter_y1 = max(left[1], right[1])
    inter_x2 = min(left[2], right[2])
    inter_y2 = min(left[3], right[3])
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union_area = left_area + right_area - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0


# Compare the worst matched box and score across all detections.
_MIN_IOU = 0.90
_MAX_SCORE_ERROR = 0.02


def _compare_detections(actual: dict, expected: list[dict]) -> tuple[list[dict], float, float, int]:
    boxes = actual.get("boxes", [])
    scores = actual.get("scores", [])
    labels = actual.get("labels", [])
    assert boxes and scores and labels, f"native {FAMILY} returned no detections"
    assert len(boxes) == len(scores) * 4 == len(labels) * 4, (
        f"native {FAMILY} returned inconsistent detection arrays"
    )
    assert actual.get("box_format") == "xyxy"
    assert actual.get("coordinate_space") == "original_image_pixels"
    assert int(actual["image_height"]) > 0 and int(actual["image_width"]) > 0
    native = [
        {
            "score": float(scores[index]),
            "label": str(labels[index]),
            "box": [float(value) for value in boxes[index * 4 : index * 4 + 4]],
        }
        for index in range(len(scores))
    ]
    assert expected, f"official {FAMILY} reference returned no detections"
    native = sorted(native, key=lambda item: -item["score"])
    reference = sorted(expected, key=lambda item: -item["score"])
    assert len(native) == len(reference), (
        f"detection count mismatch: native={len(native)} reference={len(reference)}"
    )

    # Matched on geometry, not on identity, because two-stage query selection
    # is tie-sensitive: the top-900 cut sits on score gaps of about 1e-6, so a
    # low-scoring query can legitimately swap between runs. The label is then
    # required to agree on whatever pair the geometry picked.
    matched: set[int] = set()
    worst_iou = 1.0
    worst_score = 0.0
    matching_labels = 0
    for detection in native:
        best_match = None
        best_iou = 0.0
        for index, candidate in enumerate(reference):
            if index in matched:
                continue
            iou = _box_iou(detection["box"], candidate["box"])
            if iou > best_iou:
                best_iou = iou
                best_match = index
        assert best_match is not None, (
            f"native detection {detection['label']} has no reference match"
        )
        labels_match = detection["label"].strip() == reference[best_match]["label"].strip()
        worst_iou = min(worst_iou, best_iou)
        worst_score = max(worst_score, abs(detection["score"] - reference[best_match]["score"]))
        matched.add(best_match)
        matching_labels += int(labels_match)
    print(
        f"{FAMILY} parity: {len(native)} detections, worst IoU {worst_iou:.4f}, "
        f"worst score delta {worst_score:.4f}"
    )

    return native, worst_iou, worst_score, matching_labels


def _bounds(case: dict) -> tuple[float, float]:
    """IoU floor and score tolerance of a case: its own ``min_iou`` and ``max_score_error``
    when the manifest states them, else the fp32 defaults."""
    return (float(case.get("min_iou", _MIN_IOU)),
            float(case.get("max_score_error", _MAX_SCORE_ERROR)))


def _record_outputs(tmp_path, image_path, actual, expected, worst_iou, worst_score, matching_labels,
                    bounds=(_MIN_IOU, _MAX_SCORE_ERROR)):
    from PIL import Image, ImageDraw

    views = []
    overlays = {}
    for role, detections in (("native", actual), ("reference", expected)):
        with Image.open(image_path) as source:
            overlay = source.convert("RGB")
        draw = ImageDraw.Draw(overlay)
        for detection in detections:
            coordinates = detection["box"]
            draw.rectangle(coordinates, outline="lime", width=3)
            draw.text(tuple(coordinates[:2]), f"{detection['label']} {detection['score']:.3f}", fill="lime")
        path = tmp_path / f"{role}-detections.png"
        overlay.save(path)
        overlays[role] = path
        views.append({"title": f"Detections / {role}", "image": path})
        record_evidence(role, {"detections": detections})
    record_evidence("views", views)

    scope = "independent_reference"
    checks = [
        ("detection_count", "Detection count", len(actual), "==", len(expected)),
        ("min_iou", "Minimum matched box IoU", worst_iou, ">=", bounds[0]),
        ("max_score_delta", "Maximum matched score error", worst_score, "<=", bounds[1]),
        ("labels", "Exact matched labels", matching_labels, "==", len(expected)),
    ]
    import operator

    compare = {"==": operator.eq, ">=": operator.ge, "<=": operator.le}
    record_evidence("reference_comparison", {
        "label": "Grounded detection",
        "scope": scope,
        "enforced": True,
        "native": overlays["native"],
        "reference": overlays["reference"],
        "checks": [
            {"name": name, "label": label, "scope": scope, "actual": measured,
             "operator": op, "expected": limit, "passed": compare[op](measured, limit)}
            for name, label, measured, op, limit in checks
        ],
    })


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    _, manifest, case = CASES[case_name]
    model_dir, checkpoint = _model_dir(manifest)
    binary, runtime_root = _runtime()
    image = tmp_path / "detector-input.png"
    _prepare_image(_asset(case["test_image"]), image, manifest)
    record_evidence("inputs", {
        "image": image, "prompt": case["prompt"],
        "box_threshold": case["box_threshold"], "text_threshold": case["text_threshold"],
    })
    record_evidence("checkpoint", checkpoint)

    bundle = tmp_path / manifest["bundle"]
    _build(model_dir, bundle, manifest)
    actual = _native(binary, runtime_root, bundle, case, image)
    expected = _official_reference(model_dir, image, case)
    record_evidence("native", actual)
    record_evidence("reference", expected)
    detections, iou, error, matching_labels = _compare_detections(actual, expected)
    min_iou, max_error = _bounds(case)
    if evidence_enabled():
        _record_outputs(tmp_path, image, detections, expected, iou, error, matching_labels,
                        (min_iou, max_error))
    assert iou >= min_iou, f"minimum matched IoU {iou} < {min_iou}"
    assert error <= max_error, f"maximum matched score error {error} > {max_error}"
    assert matching_labels == len(expected), "matched detection labels differ"
