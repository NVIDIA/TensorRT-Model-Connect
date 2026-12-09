# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and official-reference E2E for detr."""

from __future__ import annotations

from tools.e2e_evidence import evidence_stage, record_evidence, record_reference_comparison
from families.rt_detr_v2.tests.reporting import record_attempted_match, record_detection_views

import json
import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build

FAMILY = "rt_detr_v2"
TASKS = frozenset({"object_detection"})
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


def _model_dir(manifest: dict) -> Path:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        return _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest.get("hf_revision"), local_files_only=True
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot)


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


def _native(binary: Path, runtime_root: Path, bundle: Path, case: dict) -> dict:
    return _run_json(
        binary,
        runtime_root,
        bundle,
        case,
        "detect",
        "--image",
        str(_asset(case["test_image"])),
    )


def _official_reference(model_dir: Path, case: dict) -> list[dict]:
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection

    image = Image.open(_asset(case["test_image"])).convert("RGB")
    processor = AutoImageProcessor.from_pretrained(str(model_dir))
    model = RTDetrV2ForObjectDetection.from_pretrained(str(model_dir)).eval()
    encoding = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**encoding)
    target_sizes = torch.tensor([[image.height, image.width]])
    results = processor.post_process_object_detection(
        outputs, threshold=float(case["score_threshold"]), target_sizes=target_sizes
    )[0]
    return [
        {
            "score": float(score),
            "label": int(label),
            "box": [float(value) for value in box.tolist()],
        }
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"])
    ]


def _box_iou(left: list[float], right: list[float]) -> float:
    left_x1, left_y1, left_x2, left_y2 = left
    right_x1, right_y1, right_x2, right_y2 = right
    inter_x1 = max(left_x1, right_x1)
    inter_y1 = max(left_y1, right_y1)
    inter_x2 = min(left_x2, right_x2)
    inter_y2 = min(left_y2, right_y2)
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    left_area = max(0.0, left_x2 - left_x1) * max(0.0, left_y2 - left_y1)
    right_area = max(0.0, right_x2 - right_x1) * max(0.0, right_y2 - right_y1)
    union_area = left_area + right_area - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0


def _assert_parity(actual: dict, expected: list[dict], case: dict | None = None) -> None:
    """Match native detections to the reference.

    A case may set `min_parity_score`: only detections at or above that score are
    matched. The FP8 case does, because FP8 moves the score of a near-tie label
    (truck on the car of the test image, 0.41) by up to 0.06, close to the 0.3
    runtime threshold; its quantization is checked on the encoder memory instead.
    """
    min_score = float((case or {}).get("min_parity_score", 0.0))
    boxes = actual.get("boxes", [])
    scores = actual.get("scores", [])
    classes = actual.get("classes", [])
    assert boxes and scores and classes, "native rt_detr_v2 returned no detections"
    assert len(boxes) == len(scores) * 4 == len(classes) * 4, (
        "native rt_detr_v2 returned inconsistent detection arrays"
    )
    assert int(actual["image_height"]) > 0 and int(actual["image_width"]) > 0
    native = [
        {
            "score": float(scores[index]),
            "label": int(classes[index]),
            "box": [float(value) for value in boxes[index * 4 : index * 4 + 4]],
        }
        for index in range(len(scores))
    ]
    assert expected, "official rt_detr_v2 reference returned no detections"
    native = sorted(
        (item for item in native if item["score"] >= min_score), key=lambda item: -item["score"]
    )
    reference = sorted(
        (item for item in expected if item["score"] >= min_score), key=lambda item: -item["score"]
    )
    assert reference, f"official rt_detr_v2 reference has no detection at score {min_score}"
    assert len(native) == len(reference), (
        f"detection count mismatch: native={len(native)} reference={len(reference)}"
    )
    matched = set()
    for detection in native:
        best_match = None
        best_iou = 0.0
        for index, ref_detection in enumerate(reference):
            if index in matched:
                continue
            if int(detection["label"]) != int(ref_detection["label"]):
                continue
            iou = _box_iou(detection["box"], ref_detection["box"])
            if iou > best_iou:
                best_iou = iou
                best_match = index
        record_attempted_match(detection, reference[best_match] if best_match is not None else None, best_iou)
        assert best_match is not None, (
            f"native detection label={detection['label']} has no reference match"
        )
        assert best_iou >= 0.5, (
            f"native detection label={detection['label']} box={detection['box']} "
            f"does not overlap reference box={reference[best_match]['box']}"
        )
        assert abs(float(detection["score"]) - float(reference[best_match]["score"])) <= 0.05
        matched.add(best_match)
        record_reference_comparison(
            "Matched detection",
            detection,
            reference[best_match],
            [
                {
                    "name": "box_iou",
                    "scope": "independent_reference",
                    "actual": best_iou,
                    "operator": ">=",
                    "expected": 0.5,
                    "passed": best_iou >= 0.5,
                },
                {
                    "name": "score_error",
                    "scope": "independent_reference",
                    "actual": abs(float(detection["score"]) - float(reference[best_match]["score"])),
                    "operator": "<=",
                    "expected": 0.05,
                    "passed": abs(float(detection["score"]) - float(reference[best_match]["score"]))
                    <= 0.05,
                },
            ],
        )


def _assert_encoder_memory(model_dir: Path, manifest: dict, case: dict) -> None:
    """Compare the encoder memory (the decoder input) of the build recipe with PyTorch fp32.

    The detections cannot tell a good FP8 build from one with too small activation
    scales: a too small scale clips the AIFI layer, but the detections move by less
    than the fp16-to-FP8 noise of the scores. The encoder memory has a fixed token
    order and shows the clipping directly. This builds an engine of the backbone
    and the hybrid encoder with the same quantization as the bundle and bounds the
    relative L2 error of its output against the PyTorch model on the same pixels.
    """
    import numpy as np
    import tensorrt as trt
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection

    from families.rt_detr_v2 import config as config_module, model as family_model
    from families.rt_detr_v2.quantization import calibrate_rt_detr_v2

    image = Image.open(_asset(case["test_image"])).convert("RGB")
    processor = AutoImageProcessor.from_pretrained(str(model_dir))
    pixels = processor(images=image, return_tensors="pt")["pixel_values"].float()
    reference = RTDetrV2ForObjectDetection.from_pretrained(str(model_dir)).eval()
    captured = {}

    def keep_memory(_module, _args, kwargs):
        captured["memory"] = kwargs["encoder_hidden_states"].detach().clone()

    hook = reference.model.decoder.register_forward_pre_hook(keep_memory, with_kwargs=True)
    try:
        with torch.no_grad():
            reference(pixel_values=pixels)
    finally:
        hook.remove()
    expected = captured["memory"].numpy().astype(np.float64)

    cfg = config_module.resolve(model_dir, image_size=int(manifest["image_height"]))
    weights = family_model._load_weights(model_dir)
    quant_ctx = None
    if manifest.get("quantization") not in (None, "none"):
        quant_ctx = calibrate_rt_detr_v2(
            cfg, weights, manifest["quantization"], precision=manifest["precision"]
        )
    plan = family_model.build_encoder_engine(
        weights, cfg, precision=manifest["precision"], quant_ctx=quant_ctx
    )
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    device_pixels = pixels.cuda().contiguous()
    memory = torch.empty(tuple(engine.get_tensor_shape("memory")), device="cuda")
    context.set_tensor_address("pixel_values", device_pixels.data_ptr())
    context.set_tensor_address("memory", memory.data_ptr())
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    actual = memory.cpu().numpy().astype(np.float64)

    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert np.isfinite(actual).all(), "encoder memory has non-finite values"
    error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    bound = float(case["max_memory_error"])
    record_reference_comparison(
        "Encoder memory against the FP32 reference", actual, expected,
        [{"name": "encoder_memory_relative_l2", "scope": "independent_reference",
          "actual": error, "operator": "<=", "expected": bound, "passed": error <= bound}],
    )
    assert error <= bound, f"encoder memory relative error {error:.4f} > {bound}"


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    _, manifest, case = CASES[case_name]
    record_evidence(
        "inputs", {"manifest": manifest, "case": case, "image": TEST_ROOT / case["test_image"]}
    )
    record_evidence(
        "thresholds",
        {
            "min_parity_score": case.get("min_parity_score", 0.0),
            "min_box_iou": 0.5,
            "max_score_error": 0.05,
            **({"max_memory_error": case["max_memory_error"]} if "max_memory_error" in case else {}),
        },
    )
    model_dir = _model_dir(manifest)
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(model_dir),
            "hf_id": manifest.get("hf_id"),
            "hf_revision": manifest.get("hf_revision"),
        },
    )
    binary, runtime_root = _runtime()
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
    with evidence_stage("native"):
        actual = _native(binary, runtime_root, bundle, case)
    record_evidence("native", actual)
    with evidence_stage("reference"):
        expected = _official_reference(model_dir, case)
    record_evidence("reference", {"detections": expected})
    record_detection_views(actual, expected, _asset(case["test_image"]), tmp_path / "detection-views")
    with evidence_stage("compare"):
        _assert_parity(actual, expected, case)
    if "max_memory_error" in case:
        _assert_encoder_memory(model_dir, manifest, case)
