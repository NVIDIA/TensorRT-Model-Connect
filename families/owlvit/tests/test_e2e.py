# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and official-reference E2E for owlvit."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "owlvit"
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


def _native_test_binary(name: str) -> Path:
    """Build source-only helpers in the configured native test tree."""
    build_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--parallel", "2", "--target", name],
        check=True,
        timeout=600,
    )
    return _required_path(str(build_dir / name), name)


def _record_comparison(tmp_path, label, native, reference, checks):
    """Retain the output pair and the result of already enforced comparisons."""
    if not evidence_enabled():
        return
    import numpy as np

    paths = []
    try:
        for role, value in (("native", native), ("reference", reference)):
            if isinstance(value, np.ndarray):
                path = tmp_path / f"{label}-{role}.npz"
                np.savez_compressed(path, output=value)
            else:
                path = tmp_path / f"{label}-{role}.json"
                path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
            paths.append(path)
    except OSError as error:
        record_evidence("diagnostics", {"artifact_write_error": str(error)})
        paths = [None, None]
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "native": paths[0],
            "reference": paths[1],
            "checks": [dict({"scope": "independent_reference"}, **check) for check in checks],
        },
    )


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


def _checkpoint_identity(manifest: dict, directory: Path) -> dict:
    # An arbitrary override can establish parity, but cannot establish a Hub revision.
    override = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    return {
        "repo_id": manifest["hf_id"],
        "revision": None if override else manifest["hf_revision"],
        "directory": str(directory.resolve()),
        "provenance": "unverified_local_override" if override else "pinned_hub_snapshot",
        "precision": manifest["precision"],
    }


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
    with evidence_stage("runtime"):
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
        record_evidence(
            "native_process",
            {
                "argv": completed.args,
                "stdout": (completed.stdout or "")[-4096:],
                "stderr": (completed.stderr or "")[-16384:],
                "returncode": completed.returncode,
            },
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


def _phrases(prompt: str) -> list[str]:
    # Unicode White_Space matches ICU u_isUWhiteSpace; Python strip additionally
    # removes U+001C..U+001F, which are retained as labels by the native splitter.
    whitespace = "\t\n\v\f\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
    return [phrase.strip(" \t\n\r") for phrase in prompt.split(".") if phrase.strip(whitespace)]


def _native(binary: Path, runtime_root: Path, bundle: Path, case: dict) -> dict:
    return _run_json(
        binary,
        runtime_root,
        bundle,
        case,
        "detect",
        "--image",
        str(_asset(case["test_image"])),
        "--prompt",
        str(case["prompt"]),
        "--set",
        f"score_threshold={float(case['score_threshold'])}",
    )


def _official_reference(model_dir: Path, case: dict) -> list[dict]:
    """Official OWL-ViT predictions, mapped onto the original rectangular image."""
    with evidence_stage("reference"):
        import torch
        from PIL import Image
        from transformers import AutoProcessor, OwlViTForObjectDetection

        image = Image.open(_asset(case["test_image"])).convert("RGB")
        phrases = _phrases(str(case["prompt"]))
        processor = AutoProcessor.from_pretrained(str(model_dir))
        model = OwlViTForObjectDetection.from_pretrained(str(model_dir)).eval()
        encoding = processor(images=image, text=[phrases], return_tensors="pt")
        with torch.no_grad():
            outputs = model(**encoding)
        # OWL-ViT stretches each image axis; its postprocessor takes original H/W.
        results = processor.post_process_grounded_object_detection(
            outputs=outputs,
            threshold=float(case["score_threshold"]),
            target_sizes=torch.tensor([[image.height, image.width]]),
        )[0]
        return [
            {
                "score": float(score),
                "label": phrases[int(label)],
                "box": [float(value) for value in box.tolist()],
            }
            for score, label, box in zip(results["scores"], results["labels"], results["boxes"])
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


_IOU_FLOOR = 0.5
_SCORE_TOLERANCE = 0.05


def _bounds(case: dict) -> tuple[float, float]:
    """Box IoU floor and score tolerance of a case: its own ``min_box_iou`` and
    ``max_score_error`` when the manifest states them, else the defaults."""
    return (
        float(case.get("min_box_iou", _IOU_FLOOR)),
        float(case.get("max_score_error", _SCORE_TOLERANCE)),
    )


def _assert_parity(actual: dict, expected: list[dict], case: dict) -> None:
    iou_floor, score_tolerance = _bounds(case)
    boxes = actual.get("boxes", [])
    scores = actual.get("scores", [])
    labels = actual.get("labels", [])
    assert boxes and scores and labels, f"native {FAMILY} returned no detections"
    assert len(boxes) == len(scores) * 4 == len(labels) * 4, (
        f"native {FAMILY} returned inconsistent detection arrays"
    )
    assert actual.get("box_format") == "xyxy"
    assert actual.get("coordinate_space") == "original_image_pixels"
    assert all(math.isfinite(float(score)) for score in scores), "native scores must be finite"
    assert all(math.isfinite(float(item["score"])) for item in expected), (
        "reference scores must be finite"
    )
    assert all(math.isfinite(float(value)) for value in boxes), "native boxes must be finite"
    assert all(
        len(item["box"]) == 4 and all(math.isfinite(float(value)) for value in item["box"])
        for item in expected
    ), "reference boxes must have four finite coordinates"
    native = sorted(
        (
            {
                "score": float(scores[index]),
                "label": str(labels[index]),
                "box": [float(value) for value in boxes[index * 4 : index * 4 + 4]],
            }
            for index in range(len(scores))
        ),
        key=lambda item: -item["score"],
    )
    reference = sorted(expected, key=lambda item: -item["score"])
    assert reference, f"official {FAMILY} reference returned no detections"
    assert len(native) == len(reference), (
        f"detection count mismatch: native={len(native)} reference={len(reference)}"
    )

    # Every phrase the reference reported must also be a phrase the prompt
    # offered, so a label can never be an index that drifted.
    allowed = set(_phrases(str(case["prompt"])))

    for mine in native:
        assert mine["label"] in allowed, f"native label is not a prompt phrase: {mine['label']}"
    candidates = [
        [
            index
            for index, mine in enumerate(native)
            if mine["label"] == theirs["label"]
            and _box_iou(mine["box"], theirs["box"]) >= iou_floor
            and abs(mine["score"] - theirs["score"]) <= score_tolerance
        ]
        for theirs in reference
    ]
    owner = {}

    def assign(row, seen):
        for index in candidates[row]:
            if index in seen:
                continue
            seen.add(index)
            if index not in owner or assign(owner[index], seen):
                owner[index] = row
                return True
        return False

    for row in range(len(reference)):
        assert assign(row, set()), "No complete label/IoU/score matching exists"
    worst_iou = min(
        _box_iou(native[index]["box"], reference[row]["box"]) for index, row in owner.items()
    )
    worst_score = max(
        abs(native[index]["score"] - reference[row]["score"]) for index, row in owner.items()
    )
    record_evidence(
        "metrics",
        {"worst_iou": worst_iou, "worst_score_error": worst_score, "detection_count": len(native)},
    )
    assert worst_iou >= iou_floor, f"worst box IoU {worst_iou:.4f} below {iou_floor}"
    assert worst_score <= score_tolerance, (
        f"worst score delta {worst_score:.4f} above {score_tolerance}"
    )
    print(
        f"owlvit parity: {len(native)} detections, worst IoU {worst_iou:.4f}, "
        f"worst score delta {worst_score:.4f}"
    )

    return {"worst_iou": worst_iou, "worst_score_error": worst_score}


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "thresholds",
        {
            key: value
            for key, value in case.items()
            if any(
                word in key
                for word in ("error", "cosine", "atol", "rtol", "snr", "rmse", "max_abs")
            )
        },
    )
    for asset_key in ("image", "test_image", "audio"):
        if asset_key in case:
            for asset_path in (TEST_ROOT / case[asset_key], TEST_ROOT / "data" / case[asset_key]):
                if asset_path.is_file():
                    record_evidence("inputs", {asset_key: asset_path})
                    break
    _, manifest, case = CASES[case_name]
    binary, runtime_root = _runtime()
    with evidence_stage("checkpoint"):
        model_dir = _model_dir(manifest)
        record_evidence("checkpoint", _checkpoint_identity(manifest, model_dir))
    bundle = tmp_path / str(manifest["bundle"])
    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
    record_evidence("bundle", {"path": str(bundle), "manifest": manifest})
    with evidence_stage("comparison"):
        assert bundle.is_file()

    actual = _native(binary, runtime_root, bundle, case)
    expected = _official_reference(model_dir, case)
    iou_floor, score_tolerance = _bounds(case)
    record_evidence("thresholds", {"iou_min": iou_floor, "score_atol": score_tolerance})
    record_evidence("native", actual)
    record_evidence("reference", {"mode": "hf_transformers", "detections": expected})
    with evidence_stage("comparison"):
        try:
            comparison = _assert_parity(actual, expected, case)
        except AssertionError:
            _record_comparison(
                tmp_path,
                "detections",
                actual,
                expected,
                [
                    dict(
                        name="parity",
                        actual=False,
                        operator="==",
                        expected=True,
                        passed=False,
                        scope="contract",
                    )
                ],
            )
            raise
    if evidence_enabled():
        try:
            from PIL import Image, ImageDraw

            views = []
            native_boxes = [
                {
                    "box": actual["boxes"][i * 4 : i * 4 + 4],
                    "label": label,
                    "score": actual["scores"][i],
                }
                for i, label in enumerate(actual["labels"])
            ]
            for role, boxes in (("native", native_boxes), ("reference", expected)):
                image = Image.open(_asset(case["test_image"])).convert("RGB")
                draw = ImageDraw.Draw(image)
                for box in boxes:
                    draw.rectangle(box["box"], outline="lime", width=3)
                    draw.text(
                        tuple(box["box"][:2]), f"{box['label']}: {box['score']:.3f}", fill="lime"
                    )
                output = tmp_path / f"{role}-detections.png"
                image.save(output)
                views.append(
                    {
                        "title": f"Sample 0 / {role}",
                        "image": output,
                        "caption": "Detections in original image coordinates",
                    }
                )
            record_evidence("views", views)
        except (OSError, ValueError) as error:
            record_evidence("diagnostics", {"preview_write_error": str(error)})
    _record_comparison(
        tmp_path,
        "detections",
        actual,
        expected,
        [
            {
                "name": "box_iou",
                "actual": comparison["worst_iou"],
                "operator": ">=",
                "expected": iou_floor,
                "passed": comparison["worst_iou"] >= iou_floor,
            },
            {
                "name": "score_error",
                "actual": comparison["worst_score_error"],
                "operator": "<=",
                "expected": score_tolerance,
                "passed": comparison["worst_score_error"] <= score_tolerance,
            },
        ],
    )

    special_case = dict(case, prompt="a car <|endoftext|> beside road. CAFÉ. cafe\u0301.")
    record_evidence("inputs", {"literal_eos_prompt": special_case["prompt"]})
    special_actual = _native(binary, runtime_root, bundle, special_case)
    special_expected = _official_reference(model_dir, special_case)
    with evidence_stage("comparison"):
        try:
            special_metrics = _assert_parity(special_actual, special_expected, special_case)
        except AssertionError:
            _record_comparison(
                tmp_path,
                "literal-eos-detections",
                special_actual,
                special_expected,
                [
                    dict(
                        name="parity",
                        actual=False,
                        operator="==",
                        expected=True,
                        passed=False,
                        scope="contract",
                    )
                ],
            )
            raise
    _record_comparison(
        tmp_path,
        "literal-eos-detections",
        special_actual,
        special_expected,
        [
            {
                "name": "box_iou",
                "actual": special_metrics["worst_iou"],
                "operator": ">=",
                "expected": iou_floor,
                "passed": special_metrics["worst_iou"] >= iou_floor,
            },
            {
                "name": "score_error",
                "actual": special_metrics["worst_score_error"],
                "operator": "<=",
                "expected": score_tolerance,
                "passed": special_metrics["worst_score_error"] <= score_tolerance,
            },
        ],
    )


def test_native_clip_tokenizer(case_name, tmp_path):
    from transformers import AutoTokenizer
    from families.owlvit.model import _tokenizer_json

    _, manifest, _ = CASES[case_name]
    directory = _model_dir(manifest)
    reference = AutoTokenizer.from_pretrained(directory)
    serialized = tmp_path / "clip.json"
    serialized.write_bytes(_tokenizer_json(directory))
    probe = _native_test_binary("test_owlvit_tokenizer")
    validation = subprocess.run(
        [str(probe)], capture_output=True, text=True, check=False, timeout=120
    )
    assert validation.returncode == 0, validation.stderr
    texts = ["a1b", "a١b", "CAFÉ", "café", "cafe\u0301", "a\u2003b", "a b", "cat <|endoftext|> dog"]
    completed = subprocess.run(
        [str(_native_test_binary("test_owlvit_tokenizer")), str(serialized)],
        input=json.dumps(texts),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == [
        reference.encode(text, add_special_tokens=False) for text in texts
    ]

    boundary_texts = ["a car", "cat <|endoftext|> dog", "a car  beside road. CAFÉ. cafe\u0301."]
    production = subprocess.run(
        [str(probe), str(serialized), "--add-special-tokens"],
        input=json.dumps(boundary_texts),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=120,
    )
    assert production.returncode == 0, production.stderr
    assert json.loads(production.stdout) == [
        reference.encode(text, add_special_tokens=True) for text in boundary_texts
    ]
