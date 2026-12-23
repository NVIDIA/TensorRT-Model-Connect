# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, SDK, and official-reference E2E for omdet_turbo."""

from __future__ import annotations

import json
import math
import operator
import os
import re
import subprocess
from pathlib import Path

import pytest

from families.omdet_turbo.tokenizer import build_clip_tokenizer_json
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, record_evidence

FAMILY = "omdet_turbo"
TASKS = frozenset({"image_text_to_boxes"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"

# Calibrated on 1x NVIDIA B300 (FP32, TF32 disabled) against OmDetTurboForObjectDetection:
# - 4 healthy prompts (12 matched detections total on test_img.jpeg):
#   default ('car, mountain, sky, ocean', 2 dets) worst IoU 0.9992, score delta 0.00453;
#   across all 4 prompts worst IoU 0.9895, worst score delta 0.02389 (12/12 labels exact).
# - 2 defective negative controls on the default prompt:
#   unmasked task_attn_bias drops sky (1 vs 2 dets) and shifts car score by 0.1470;
#   wrong EOS pooling index drops all detections (0 vs 2 dets).
# - FP16 engine (TensorRT 11.5, B200 and B300) on the default prompt: worst IoU 0.9984,
#   score delta 0.0056.
# Bounds keep headroom for aarch64/GB300 while rejecting both defective controls.
_MIN_IOU = 0.95
_MAX_SCORE_ERROR = 0.04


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


def _selection(config) -> tuple[set[str], set[str]]:
    model_filters: set[str] = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcase_filters: set[str] = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    return model_filters, testcase_filters


def _collected_cases(items) -> set[str]:
    cases: set[str] = set()
    for item in items:
        params = getattr(getattr(item, "callspec", None), "params", {})
        if re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "") and "case_name" in params:
            cases.add(str(params["case_name"]))
    return cases


def _require_selected(case_name: str, manifest: dict, config, collected: set[str]) -> None:
    models, testcases = _selection(config)
    if os.environ.get("TRTMC_E2E") != "1" and not (models or testcases):
        pytest.skip("direct E2E requires TRTMC_E2E=1 or an explicit E2E selector")
    if models and not ({FAMILY, manifest["name"], case_name} & models):
        pytest.skip(f"{case_name} was not selected")
    if testcases and case_name not in testcases:
        selected = {
            name for name, (_, other, _) in CASES.items() if {FAMILY, other["name"], name} & models
        }
        if models and not (selected & testcases):
            pytest.fail(
                f"--e2e-testcase {sorted(testcases)} matches none of the selected {FAMILY} cases: "
                f"{sorted(selected)}"
            )
        if not models and not (testcases & collected):
            pytest.fail(
                f"--e2e-testcase {sorted(testcases)} matches no E2E case collected in this session"
            )
        pytest.skip(f"{case_name} was not selected")


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        names = sorted(CASES)
        metafunc.parametrize("case_name", names, ids=names)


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


def _runtime() -> tuple[Path, Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    build_dir = _required_path(
        os.environ.get("TRTMC_NATIVE_BUILD_DIR") or str(runtime_root), "TRTMC_NATIVE_BUILD_DIR"
    )
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= 1, f"selected {FAMILY} E2E requires one GPU"
    return (binary, runtime_root, build_dir)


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
            fp32_layers=tuple(int(layer) for layer in manifest.get("fp32_layers", ())),
        )
    )


def _run_subprocess_json(invocation: list[str], runtime_root: Path, timeout_s: int) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    completed = subprocess.run(
        invocation,
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout_s,
    )
    payloads = []
    for line in completed.stdout.splitlines():
        start = line.find("{")
        if start >= 0:
            try:
                payloads.append(json.loads(line[start:]))
            except json.JSONDecodeError:
                pass
    assert payloads, f"command returned no JSON: {completed.stdout[-1000:]}"
    assert all(payload == payloads[0] for payload in payloads)
    return payloads[0]


def _asset(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = TEST_ROOT / path
    assert path.is_file(), f"selected {FAMILY} E2E asset does not exist: {path}"
    return path


def _native_cli(binary: Path, runtime_root: Path, bundle: Path, case: dict, image: Path) -> dict:
    return _run_subprocess_json(
        [
            str(binary),
            "detect",
            str(bundle),
            "--runtime-root",
            str(runtime_root),
            "--image",
            str(image),
            "--prompt",
            str(case["prompt"]),
            "--set",
            f"score_threshold={float(case['score_threshold'])}",
            "--set",
            f"nms_threshold={float(case['nms_threshold'])}",
        ],
        runtime_root,
        int(case.get("runtime_timeout_s", 3600)),
    )


def _run_sdk_consumers(
    build_dir: Path, runtime_root: Path, bundle: Path, case: dict, image: Path, tmp_path: Path
) -> list[dict]:
    import numpy as np
    from PIL import Image

    with Image.open(image) as src:
        rgb = np.asarray(src.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = rgb.shape
    raw_path = tmp_path / "sdk_input_rgb_f32.bin"
    np.ascontiguousarray(rgb, dtype=np.float32).tofile(raw_path)

    results = []
    for suffix in ("c", "cpp"):
        consumer = build_dir / f"test_{FAMILY}_sdk_{suffix}"
        assert consumer.is_file(), f"missing SDK consumer binary: {consumer}"
        payload = _run_subprocess_json(
            [
                str(consumer),
                str(bundle),
                str(runtime_root),
                str(raw_path),
                str(h),
                str(w),
                str(case["prompt"]),
                str(float(case["score_threshold"])),
                str(float(case["nms_threshold"])),
            ],
            runtime_root,
            int(case.get("runtime_timeout_s", 3600)),
        )
        results.append(payload)
    return results


def _official_reference(model_dir: Path, image_path: Path, case: dict) -> list[dict]:
    import torch
    from PIL import Image
    from safetensors.torch import load_file
    from transformers import AutoProcessor, OmDetTurboConfig, OmDetTurboForObjectDetection, TimmBackboneConfig
    from transformers.models.timm_backbone.modeling_timm_backbone import TimmBackbone

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    classes = [item.strip() for item in str(case["prompt"]).split(",") if item.strip()]
    task = f"Detect {', '.join(classes)}."

    # In transformers 5.2.0, consolidate_backbone_kwargs_to_config probes the Hub via
    # repo_exists(backbone) when backbone_config is null, and load_backbone omits extra
    # backbone_kwargs (img_size, always_partition) when constructing TimmBackbone. Build
    # TimmBackbone directly with config.json's backbone_kwargs and load the exact checkpoint.
    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    backbone_name = raw_cfg.pop("backbone", "swin_tiny_patch4_window7_224")
    backbone_kwargs = dict(raw_cfg.pop("backbone_kwargs", None) or {})
    out_indices = backbone_kwargs.pop("out_indices", raw_cfg.get("backbone_out_indices", [1, 2, 3]))
    raw_cfg["backbone_config"] = TimmBackboneConfig(backbone=backbone_name, out_indices=out_indices)
    config = OmDetTurboConfig(**raw_cfg)

    model = OmDetTurboForObjectDetection(config)
    model.vision_backbone.vision_backbone = TimmBackbone(config.backbone_config, **backbone_kwargs)
    state_dict = load_file(str(model_dir / "model.safetensors"))
    model.load_state_dict(state_dict, strict=True)
    model.eval().to("cuda")

    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True, use_fast=False)

    encoding = processor(images=image, text=[classes], task=[task], return_tensors="pt").to("cuda")
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.inference_mode():
            outputs = model(**encoding)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    results = processor.post_process_grounded_object_detection(
        outputs,
        text_labels=[classes],
        threshold=float(case["score_threshold"]),
        nms_threshold=float(case["nms_threshold"]),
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


def _parse_native(actual: dict) -> list[dict]:
    boxes = actual.get("boxes", [])
    scores = actual.get("scores", [])
    labels = actual.get("labels", [])
    assert boxes and scores and labels, f"native {FAMILY} returned no detections"
    assert len(boxes) == len(scores) * 4 == len(labels) * 4
    assert actual.get("box_format") == "xyxy"
    assert actual.get("coordinate_space") == "original_image_pixels"
    assert actual.get("parse_complete") is True
    assert int(actual["image_height"]) > 0 and int(actual["image_width"]) > 0
    return [
        {
            "score": float(scores[i]),
            "label": str(labels[i]),
            "box": [float(v) for v in boxes[i * 4 : i * 4 + 4]],
        }
        for i in range(len(scores))
    ]


def _assert_finite_detections(detections: list[dict], role: str) -> None:
    for det in detections:
        assert math.isfinite(det["score"]), f"{role} detection contains non-finite score: {det}"
        assert len(det["box"]) == 4 and all(math.isfinite(v) for v in det["box"]), (
            f"{role} detection contains non-finite box coordinates: {det}"
        )


def _compare_detections(actual: dict, expected: list[dict]) -> tuple[list[dict], float, float, int]:
    native_raw = _parse_native(actual)
    assert expected, f"official {FAMILY} reference returned no detections"
    _assert_finite_detections(native_raw, "native")
    _assert_finite_detections(expected, "reference")
    native = sorted(native_raw, key=lambda item: -item["score"])
    reference = sorted(expected, key=lambda item: -item["score"])
    assert len(native) == len(reference), (
        f"detection count mismatch: native={len(native)} reference={len(reference)}"
    )

    matched: set[int] = set()
    worst_iou = 1.0
    worst_score = 0.0
    matching_labels = 0
    for det in native:
        det_label = det["label"].strip()
        best_idx = None
        best_iou = -1.0
        for idx, cand in enumerate(reference):
            if idx in matched or cand["label"].strip() != det_label:
                continue
            iou = _box_iou(det["box"], cand["box"])
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        assert best_idx is not None, f"native detection {det['label']} has no same-label reference match"
        matched.add(best_idx)
        worst_iou = min(worst_iou, best_iou)
        worst_score = max(worst_score, abs(det["score"] - reference[best_idx]["score"]))
        matching_labels += 1
    print(
        f"{FAMILY} parity: {len(native)} detections, worst IoU {worst_iou:.4f}, "
        f"worst score delta {worst_score:.5f}"
    )
    return native, worst_iou, worst_score, matching_labels


def _record_outputs(
    tmp_path: Path,
    image_path: Path,
    actual: list[dict],
    expected: list[dict],
    worst_iou: float,
    worst_score: float,
    matching_labels: int,
) -> None:
    from PIL import Image, ImageDraw

    views = []
    overlays = {}
    for role, detections in (("native", actual), ("reference", expected)):
        with Image.open(image_path) as source:
            overlay = source.convert("RGB")
        draw = ImageDraw.Draw(overlay)
        for det in detections:
            coords = det["box"]
            draw.rectangle(coords, outline="lime", width=3)
            draw.text((coords[0] + 2, max(0.0, coords[1] - 12)), f"{det['label']} {det['score']:.3f}", fill="lime")
        out_path = tmp_path / f"{role}-detections.png"
        overlay.save(out_path)
        overlays[role] = out_path
        views.append({"title": f"Detections / {role}", "image": out_path})
        record_evidence(role, {"detections": detections, "image": out_path})
    record_evidence("views", views)

    scope = "independent_reference"
    checks = [
        ("detection_count", "Detection count", len(actual), "==", len(expected)),
        ("min_iou", "Minimum matched box IoU", worst_iou, ">=", _MIN_IOU),
        ("max_score_delta", "Maximum matched score error", worst_score, "<=", _MAX_SCORE_ERROR),
        ("labels", "Exact matched labels", matching_labels, "==", len(expected)),
    ]
    compare = {"==": operator.eq, ">=": operator.ge, "<=": operator.le}
    record_evidence(
        "reference_comparison",
        {
            "label": "Zero-shot grounded object detection",
            "scope": scope,
            "enforced": True,
            "native": overlays["native"],
            "reference": overlays["reference"],
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": scope,
                    "actual": measured,
                    "operator": op,
                    "expected": limit,
                    "passed": compare[op](measured, limit),
                }
                for name, label, measured, op, limit in checks
            ],
        },
    )


def _verify_tokenizer_parity(
    build_dir: Path, runtime_root: Path, model_dir: Path, manifest: dict, tmp_path: Path
) -> None:
    """Verify the C++ CLIP BPE tokenizer matches Hugging Face CLIPTokenizerFast on the real vocab."""
    from transformers import AutoTokenizer

    from families.omdet_turbo import config as config_module

    image_size = int(manifest.get("image_height") or config_module.DEFAULT_IMAGE_SIZE)
    text_cfg = config_module.resolve(model_dir, image_size=image_size)["text"]
    vocab_size = int(text_cfg["vocab_size"])
    max_length = int(text_cfg["max_position_embeddings"])

    tok_bytes = build_clip_tokenizer_json(
        model_dir, expected_vocab_size=vocab_size, expected_max_length=max_length
    )
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_bytes(tok_bytes)

    frontend = build_dir / f"test_{FAMILY}_frontend"
    assert frontend.is_file(), f"missing frontend binary: {frontend}"

    prompts = [
        "car",
        "Detect car, mountain, sky, ocean.",
        "don't can't it's we're they've I'm he'll she'd",
        "room 2026 floor 42",
        "  hello,\tworld!!\n  foo---bar  ",
        "Café ΣΙΓΜΑ naïve 日本語",
        "car<|endoftext|>sky",
        "car<|STARTOFTEXT|>sky",
        "car<|ENDOFTEXT|>sky",
        " ".join(["detection"] * (max_length + 15)),
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    completed = subprocess.run(
        [str(frontend), "--batch-encode", str(tok_path)],
        input=json.dumps(prompts),
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    native_rows = json.loads(completed.stdout)
    assert len(native_rows) == len(prompts)

    hf_tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)
    ref_rows = []
    id_matches = 0
    attn_matches = 0
    eos_matches = 0
    for prompt, row in zip(prompts, native_rows):
        ref = hf_tok(
            prompt,
            add_special_tokens=True,
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )
        ref_ids = [int(v) for v in ref["input_ids"]]
        ref_attn_len = int(sum(ref["attention_mask"]))
        ref_eos_idx = ref_ids.index(max(ref_ids))
        ref_rows.append(
            {"input_ids": ref_ids, "attention_length": ref_attn_len, "eos_index": ref_eos_idx}
        )
        id_matches += int(row["input_ids"] == ref_ids)
        attn_matches += int(row["attention_length"] == ref_attn_len)
        eos_matches += int(row["eos_index"] == ref_eos_idx)

    if evidence_enabled():
        native_tok_file = tmp_path / "native-tokenizer.json"
        ref_tok_file = tmp_path / "reference-tokenizer.json"
        native_tok_file.write_text(
            json.dumps({"prompts": prompts, "rows": native_rows}), encoding="utf-8"
        )
        ref_tok_file.write_text(
            json.dumps({"prompts": prompts, "rows": ref_rows}), encoding="utf-8"
        )
        scope = "independent_reference"
        n = len(prompts)
        record_evidence(
            "reference_comparison",
            {
                "label": "CLIP BPE tokenizer parity",
                "scope": scope,
                "enforced": True,
                "native": native_tok_file,
                "reference": ref_tok_file,
                "checks": [
                    {
                        "name": "input_ids_exact",
                        "label": "Exact input_ids matches",
                        "scope": scope,
                        "actual": id_matches,
                        "operator": "==",
                        "expected": n,
                        "passed": id_matches == n,
                    },
                    {
                        "name": "attention_length_exact",
                        "label": "Exact attention_length matches",
                        "scope": scope,
                        "actual": attn_matches,
                        "operator": "==",
                        "expected": n,
                        "passed": attn_matches == n,
                    },
                    {
                        "name": "eos_index_exact",
                        "label": "Exact eos_index matches",
                        "scope": scope,
                        "actual": eos_matches,
                        "operator": "==",
                        "expected": n,
                        "passed": eos_matches == n,
                    },
                ],
            },
        )

    for prompt, row, ref_row in zip(prompts, native_rows, ref_rows):
        assert row["input_ids"] == ref_row["input_ids"], f"tokenizer mismatch on {prompt!r}"
        assert row["attention_length"] == ref_row["attention_length"], (
            f"attention_length mismatch on {prompt!r}"
        )
        assert row["eos_index"] == ref_row["eos_index"], f"eos_index mismatch on {prompt!r}"


def test_official_checkpoint_e2e(
    case_name: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    from PIL import Image

    _, manifest, case = CASES[case_name]
    _require_selected(case_name, manifest, request.config, _collected_cases(request.session.items))
    model_dir, checkpoint = _model_dir(manifest)
    binary, runtime_root, build_dir = _runtime()
    _verify_tokenizer_parity(build_dir, runtime_root, model_dir, manifest, tmp_path)
    # Decode JPEG once to a lossless PNG so stb_image (CLI) and Pillow (SDK / reference)
    # observe identical RGB pixels without JPEG decoder LSB drift.
    image = tmp_path / "detector-input.png"
    with Image.open(_asset(case["test_image"])) as src:
        src.convert("RGB").save(image)
    record_evidence(
        "inputs",
        {
            "image": image,
            "prompt": case["prompt"],
            "score_threshold": case["score_threshold"],
            "nms_threshold": case["nms_threshold"],
        },
    )
    record_evidence("checkpoint", checkpoint)

    bundle = tmp_path / manifest["bundle"]
    _build(model_dir, bundle, manifest)
    actual = _native_cli(binary, runtime_root, bundle, case, image)
    expected = _official_reference(model_dir, image, case)

    # Verify direct C and C++ SDK consumers match the native CLI on identical pixels.
    sdk_c, sdk_cpp = _run_sdk_consumers(build_dir, runtime_root, bundle, case, image, tmp_path)
    for sdk_payload in (sdk_c, sdk_cpp):
        assert sdk_payload["labels"] == actual["labels"]
        assert len(sdk_payload["scores"]) == len(actual["scores"])
        assert len(sdk_payload["boxes"]) == len(actual["boxes"])
        for a, b in zip(sdk_payload["scores"], actual["scores"]):
            assert abs(float(a) - float(b)) <= 1e-5
        for a, b in zip(sdk_payload["boxes"], actual["boxes"]):
            assert abs(float(a) - float(b)) <= 1e-3

    detections, iou, error, matching_labels = _compare_detections(actual, expected)
    if evidence_enabled():
        _record_outputs(tmp_path, image, detections, expected, iou, error, matching_labels)
    assert iou >= _MIN_IOU, f"minimum matched IoU {iou} < {_MIN_IOU}"
    assert error <= _MAX_SCORE_ERROR, f"maximum matched score error {error} > {_MAX_SCORE_ERROR}"
    assert matching_labels == len(expected), "matched detection labels differ"
