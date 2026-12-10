# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native CLI and C/C++ SDK runs, and ONNXRuntime + Transformers reference for EdgeTAM.

The independent reference uses `Sam2ImageProcessorFast` (Transformers v5.2.0, offline) for exact
image preprocessing and mask upsampling (`post_process_masks`) and `onnxruntime` CPU FP32 sessions
on the checkpoint's `onnx/vision_encoder.onnx` and `onnx/prompt_encoder_mask_decoder.onnx`.
Both point prompts (`trtmc segment-prompted`, C SDK, C++ SDK) and box prompts (C SDK, C++ SDK) are
compared against the reference, and visual overlay PNGs are recorded for E2E evidence reports.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant


FAMILY = "edgetam"
TASK = "image_points_to_masks"
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
THRESHOLD_ROOT = TEST_ROOT / "thresholds"


def _cases() -> dict[str, tuple[dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] == TASK
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result
            result[name] = (manifest, case)
    assert result
    return result


CASES = _cases()


def _values(raw_values) -> set[str]:
    return {
        value.strip() for raw in raw_values or [] for value in str(raw).split(",") if value.strip()
    }


_UNMATCHED_TESTCASE = "__unmatched_testcase__"


def _collected_e2e_cases(items) -> set[str]:
    cases: set[str] = set()
    for item in items:
        if not item.originalname.startswith("test_") or "e2e" not in item.originalname:
            continue
        callspec = getattr(item, "callspec", None)
        if callspec is None:
            continue
        case_name = callspec.params.get("case_name")
        if isinstance(case_name, str) and case_name != _UNMATCHED_TESTCASE:
            cases.add(case_name)
    return cases


def _selected_cases(config) -> list[str] | None:
    models = _values(config.getoption("--e2e-model", default=[]))
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcases = _values(config.getoption("--e2e-testcase", default=[]))
    if not models and not testcases:
        return None
    selected = [
        name
        for name, (manifest, _) in CASES.items()
        if (not models or models & {FAMILY, name, manifest["name"]})
        and (not testcases or name in testcases)
    ]
    own_names = {FAMILY, *CASES, *(manifest["name"] for manifest, _ in CASES.values())}
    if not selected and (models | testcases) & own_names:
        raise pytest.UsageError(
            f"the E2E selection names {FAMILY} but matches none of its testcases "
            f"(models: {sorted(models)}, testcases: {sorted(testcases)}; available: {sorted(CASES)})"
        )
    if not selected and testcases and not models:
        return [_UNMATCHED_TESTCASE]
    return selected


def _verify_unmatched_testcase(request) -> None:
    testcases = _values(request.config.getoption("--e2e-testcase", default=[]))
    collected = _collected_e2e_cases(request.session.items)
    if testcases & collected:
        pytest.skip(f"selected --e2e-testcase {sorted(testcases)} belongs to another family")
    pytest.fail(f"--e2e-testcase {sorted(testcases)} matches no E2E case collected in this session")


def pytest_generate_tests(metafunc) -> None:
    if "case_name" not in metafunc.fixturenames:
        return
    selected = _selected_cases(metafunc.config)
    if selected is None:
        selected = [
            pytest.param(
                name,
                marks=pytest.mark.skip(reason="the real EdgeTAM E2E requires explicit selection"),
                id=name,
            )
            for name in CASES
        ]
    metafunc.parametrize("case_name", selected)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected EdgeTAM E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected EdgeTAM E2E {label} does not exist: {path}"
    return path


def _model_dir(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download

    offline = os.environ.get("HF_HUB_OFFLINE", "").strip().upper() in {"1", "TRUE", "YES", "ON"}
    kwargs = {"local_files_only": True} if offline else {}
    return Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            allow_patterns=[
                "*.json",
                "README.md",
                "onnx/vision_encoder.onnx",
                "onnx/vision_encoder.onnx_data",
                "onnx/prompt_encoder_mask_decoder.onnx",
                "onnx/prompt_encoder_mask_decoder.onnx_data",
            ],
            **kwargs,
        )
    )


def _run_json(command: list[str]) -> dict:
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise AssertionError(
            f"command failed ({completed.returncode}): {shlex.join(command)}\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return json.loads(completed.stdout)


def _reference_run(
    model_dir: Path,
    image_path: Path,
    *,
    point_xy: tuple[float, float] | None = None,
    box_xyxy: tuple[float, float, float, float] | None = None,
    float_input: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    import onnxruntime as ort
    import torch
    from PIL import Image
    from transformers import Sam2ImageProcessorFast

    image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = image.size
    ip = Sam2ImageProcessorFast.from_pretrained(str(model_dir), local_files_only=True)
    if float_input:
        rgb_f32 = np.asarray(image, dtype=np.float32) / 255.0
        pv = ip(
            images=torch.from_numpy(rgb_f32).permute(2, 0, 1),
            do_rescale=False,
            return_tensors="pt",
        )["pixel_values"].numpy()
    else:
        pv = ip(images=image, return_tensors="pt")["pixel_values"].numpy()

    ve = ort.InferenceSession(
        str(model_dir / "onnx/vision_encoder.onnx"), providers=["CPUExecutionProvider"]
    )
    dec = ort.InferenceSession(
        str(model_dir / "onnx/prompt_encoder_mask_decoder.onnx"), providers=["CPUExecutionProvider"]
    )
    emb0, emb1, emb2 = ve.run(None, {"pixel_values": pv})

    scale_x = 1024.0 / float(orig_w)
    scale_y = 1024.0 / float(orig_h)
    if point_xy is not None:
        pts = np.array([[[[point_xy[0] * scale_x, point_xy[1] * scale_y]]]], dtype=np.float32)
        lbs = np.array([[[1]]], dtype=np.int64)
        boxes = np.zeros((1, 0, 4), dtype=np.float32)
    else:
        assert box_xyxy is not None
        x1, y1, x2, y2 = box_xyxy
        pts = np.zeros((1, 1, 0, 2), dtype=np.float32)
        lbs = np.zeros((1, 1, 0), dtype=np.int64)
        boxes = np.array(
            [[[x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y]]], dtype=np.float32
        )

    iou_scores, pred_masks, _ = dec.run(
        None,
        {
            "input_points": pts,
            "input_labels": lbs,
            "input_boxes": boxes,
            "image_embeddings.0": emb0,
            "image_embeddings.1": emb1,
            "image_embeddings.2": emb2,
        },
    )
    upsampled = ip.post_process_masks(
        torch.from_numpy(pred_masks),
        original_sizes=[[orig_h, orig_w]],
        binarize=False,
    )[0][0].numpy()
    return iou_scores[0, 0].astype(np.float32), upsampled.astype(np.float32)


def _binary_iou(a_logits: np.ndarray, b_logits: np.ndarray) -> float:
    a = a_logits > 0.0
    b = b_logits > 0.0
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 1.0
    inter = int(np.logical_and(a, b).sum())
    return float(inter) / float(union)


def _render_mask_overlay(
    image_path: Path,
    mask_logits: np.ndarray,
    out_path: Path,
    *,
    point_xy: tuple[float, float] | None = None,
    box_xyxy: tuple[float, float, float, float] | None = None,
    tint_rgb: tuple[int, int, int] = (30, 180, 255),
) -> Path:
    from PIL import Image, ImageDraw

    base = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
    fg = mask_logits > 0.0
    blended = base.copy()
    tint = np.array(tint_rgb, dtype=np.float32)
    blended[fg] = 0.55 * blended[fg] + 0.45 * tint
    out_img = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(out_img)
    if point_xy is not None:
        px, py = point_xy
        r = 6
        draw.ellipse(
            (px - r, py - r, px + r, py + r), fill=(255, 60, 60), outline=(255, 255, 255), width=2
        )
    if box_xyxy is not None:
        draw.rectangle(box_xyxy, outline=(255, 220, 40), width=3)
    out_img.save(out_path)
    return out_path


@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
def test_edgetam_e2e(case_name: str, request, tmp_path: Path) -> None:
    if case_name == _UNMATCHED_TESTCASE:
        _verify_unmatched_testcase(request)

    manifest, case = CASES[case_name]
    thresholds = json.loads((THRESHOLD_ROOT / f"{case_name}.json").read_text(encoding="utf-8"))[
        "threshold_overrides"
    ]
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    build_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    image_path = TEST_ROOT / case["test_image"]
    assert image_path.is_file()

    from PIL import Image

    with Image.open(image_path) as im:
        orig_w, orig_h = im.size
        rgb_f32 = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0

    point_x = float(np.floor(float(case["point_x_frac"]) * orig_w))
    point_y = float(np.floor(float(case["point_y_frac"]) * orig_h))
    box_xyxy = tuple(float(v) for v in case["box_xyxy"])

    model_dir = _model_dir(manifest)
    bundle_path = tmp_path / manifest["bundle"]

    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle_path,
                family=FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                tensor_parallel_size=int(manifest["tensor_parallel_size"]),
            )
        )
    assert bundle_path.is_file()

    # 1. Native CLI `segment-prompted` (uint8 image path)
    with evidence_stage("native_cli"):
        cli_json = _run_json(
            [
                str(binary),
                "segment-prompted",
                str(bundle_path),
                "--runtime-root",
                str(runtime_root),
                "--image",
                str(image_path),
                "--point-x",
                str(case["point_x_frac"]),
                "--point-y",
                str(case["point_y_frac"]),
                "--foreground",
                "true",
            ]
        )
    assert cli_json["num_masks"] == 3
    assert cli_json["height"] == orig_h and cli_json["width"] == orig_w
    assert cli_json["mask_kind"] == "logits"
    assert cli_json["low_res_height"] == 256 and cli_json["low_res_width"] == 256
    cli_ious = np.asarray(cli_json["iou_scores"], dtype=np.float32)
    cli_masks = np.asarray(cli_json["masks"], dtype=np.float32).reshape(3, orig_h, orig_w)

    # 2. Public C and C++ SDK consumers (float32 image path: point + box tasks)
    rgb_f32_path = tmp_path / "input_rgb.f32"
    rgb_f32_path.write_bytes(rgb_f32.tobytes())
    sdk_c = _required_path(str(build_dir / "test_edgetam_sdk_c"), "test_edgetam_sdk_c")
    sdk_cpp = _required_path(str(build_dir / "test_edgetam_sdk_cpp"), "test_edgetam_sdk_cpp")

    with evidence_stage("native_sdk"):
        c_pt_path = tmp_path / "c_pt.f32"
        c_pt = _run_json(
            [
                str(sdk_c),
                "point",
                str(bundle_path),
                str(runtime_root),
                str(rgb_f32_path),
                str(orig_h),
                str(orig_w),
                str(point_x),
                str(point_y),
                "1",
                str(c_pt_path),
            ]
        )
        c_pt_masks = np.frombuffer(c_pt_path.read_bytes(), dtype=np.float32).reshape(
            3, orig_h, orig_w
        )

        cpp_pt_path = tmp_path / "cpp_pt.f32"
        cpp_pt = _run_json(
            [
                str(sdk_cpp),
                "point",
                str(bundle_path),
                str(runtime_root),
                str(rgb_f32_path),
                str(orig_h),
                str(orig_w),
                str(point_x),
                str(point_y),
                "1",
                str(cpp_pt_path),
            ]
        )
        cpp_pt_masks = np.frombuffer(cpp_pt_path.read_bytes(), dtype=np.float32).reshape(
            3, orig_h, orig_w
        )
        np.testing.assert_allclose(c_pt_masks, cpp_pt_masks, atol=1e-6)

        c_bx_path = tmp_path / "c_bx.f32"
        c_bx = _run_json(
            [
                str(sdk_c),
                "box",
                str(bundle_path),
                str(runtime_root),
                str(rgb_f32_path),
                str(orig_h),
                str(orig_w),
                *(str(v) for v in box_xyxy),
                str(c_bx_path),
            ]
        )
        c_bx_masks = np.frombuffer(c_bx_path.read_bytes(), dtype=np.float32).reshape(
            3, orig_h, orig_w
        )

        cpp_bx_path = tmp_path / "cpp_bx.f32"
        cpp_bx = _run_json(
            [
                str(sdk_cpp),
                "box",
                str(bundle_path),
                str(runtime_root),
                str(rgb_f32_path),
                str(orig_h),
                str(orig_w),
                *(str(v) for v in box_xyxy),
                str(cpp_bx_path),
            ]
        )
        cpp_bx_masks = np.frombuffer(cpp_bx_path.read_bytes(), dtype=np.float32).reshape(
            3, orig_h, orig_w
        )
        np.testing.assert_allclose(c_bx_masks, cpp_bx_masks, atol=1e-6)

    # 3. Independent ONNXRuntime + Sam2ImageProcessorFast FP32 reference.
    # Both `trtmc` CLI (`detail::read_image`) and the C/C++ SDK consumers pass ImageFormat::Float32
    # pixels in [0, 1], so all three native paths use the matching float32 reference path.
    with evidence_stage("reference"):
        ref_pt_f32_iou, ref_pt_f32_masks = _reference_run(
            model_dir, image_path, point_xy=(point_x, point_y), float_input=True
        )
        ref_pt_u8_iou, ref_pt_u8_masks = ref_pt_f32_iou, ref_pt_f32_masks
        ref_bx_f32_iou, ref_bx_f32_masks = _reference_run(
            model_dir, image_path, box_xyxy=box_xyxy, float_input=True
        )

    # Compute parity metrics (CLI point, SDK point, SDK box)
    assert cli_ious.shape == (3,)
    assert ref_pt_u8_iou.shape == (3,)
    assert ref_bx_f32_iou.shape == (3,)
    c_pt_ious = np.asarray(c_pt["iou_scores"], dtype=np.float32)
    c_bx_ious = np.asarray(c_bx["iou_scores"], dtype=np.float32)
    assert c_pt_ious.shape == (3,)
    assert c_bx_ious.shape == (3,)

    best_pt_idx = int(np.argmax(ref_pt_u8_iou))
    best_bx_idx = int(np.argmax(ref_bx_f32_iou))

    cli_iou_diff = float(np.max(np.abs(cli_ious - ref_pt_u8_iou)))
    cli_logit_max = float(np.max(np.abs(cli_masks - ref_pt_u8_masks)))
    cli_logit_mean = float(np.mean(np.abs(cli_masks - ref_pt_u8_masks)))
    cli_mask_iou = _binary_iou(cli_masks[best_pt_idx], ref_pt_u8_masks[best_pt_idx])

    sdk_pt_iou_diff = float(np.max(np.abs(c_pt_ious - ref_pt_f32_iou)))
    sdk_pt_logit_max = float(np.max(np.abs(c_pt_masks - ref_pt_f32_masks)))
    sdk_pt_logit_mean = float(np.mean(np.abs(c_pt_masks - ref_pt_f32_masks)))
    sdk_pt_mask_iou = _binary_iou(c_pt_masks[best_pt_idx], ref_pt_f32_masks[best_pt_idx])

    sdk_bx_iou_diff = float(np.max(np.abs(c_bx_ious - ref_bx_f32_iou)))
    sdk_bx_logit_max = float(np.max(np.abs(c_bx_masks - ref_bx_f32_masks)))
    sdk_bx_logit_mean = float(np.mean(np.abs(c_bx_masks - ref_bx_f32_masks)))
    sdk_bx_mask_iou = _binary_iou(c_bx_masks[best_bx_idx], ref_bx_f32_masks[best_bx_idx])

    # Render visual overlays for human inspection in report.html
    native_pt_overlay = _render_mask_overlay(
        image_path,
        cli_masks[best_pt_idx],
        tmp_path / "native_point_overlay.png",
        point_xy=(point_x, point_y),
    )
    ref_pt_overlay = _render_mask_overlay(
        image_path,
        ref_pt_u8_masks[best_pt_idx],
        tmp_path / "reference_point_overlay.png",
        point_xy=(point_x, point_y),
    )
    native_bx_overlay = _render_mask_overlay(
        image_path,
        c_bx_masks[best_bx_idx],
        tmp_path / "native_box_overlay.png",
        box_xyxy=box_xyxy,
        tint_rgb=(80, 230, 120),
    )
    ref_bx_overlay = _render_mask_overlay(
        image_path,
        ref_bx_f32_masks[best_bx_idx],
        tmp_path / "reference_box_overlay.png",
        box_xyxy=box_xyxy,
        tint_rgb=(80, 230, 120),
    )

    record_evidence(
        "inputs",
        {
            "image": image_path,
            "prompt": f"point=({point_x:.0f}, {point_y:.0f}) fg=1; box={list(box_xyxy)}",
        },
    )
    record_evidence(
        "native",
        {
            "image": native_pt_overlay,
            "iou_scores": cli_ious.tolist(),
            "best_mask_index": best_pt_idx,
            "box_iou_scores": c_bx["iou_scores"],
        },
    )
    record_evidence(
        "reference",
        {
            "image": ref_pt_overlay,
            "iou_scores": ref_pt_u8_iou.tolist(),
            "best_mask_index": best_pt_idx,
            "box_iou_scores": ref_bx_f32_iou.tolist(),
        },
    )
    record_evidence(
        "views",
        [
            {"title": "Point prompt — Native TRT overlay", "path": native_pt_overlay},
            {"title": "Point prompt — Reference ONNXRuntime overlay", "path": ref_pt_overlay},
            {"title": "Box prompt — Native C/C++ SDK overlay", "path": native_bx_overlay},
            {"title": "Box prompt — Reference ONNXRuntime overlay", "path": ref_bx_overlay},
        ],
    )
    record_evidence("thresholds", thresholds)

    pt_checks = [
        {
            "name": "point_iou_max_abs",
            "label": "Point prompt IoU max abs diff",
            "scope": "independent_reference",
            "actual": cli_iou_diff,
            "operator": "<=",
            "expected": thresholds["max_iou_abs_diff"],
            "passed": cli_iou_diff <= thresholds["max_iou_abs_diff"],
        },
        {
            "name": "point_logit_max_abs",
            "label": "Point prompt mask logit max abs diff",
            "scope": "independent_reference",
            "actual": cli_logit_max,
            "operator": "<=",
            "expected": thresholds["max_mask_logit_abs_diff"],
            "passed": cli_logit_max <= thresholds["max_mask_logit_abs_diff"],
        },
        {
            "name": "point_logit_mean_abs",
            "label": "Point prompt mask logit mean abs diff",
            "scope": "independent_reference",
            "actual": cli_logit_mean,
            "operator": "<=",
            "expected": thresholds["mean_mask_logit_abs_diff"],
            "passed": cli_logit_mean <= thresholds["mean_mask_logit_abs_diff"],
        },
        {
            "name": "point_binary_mask_iou",
            "label": "Point prompt best binary mask IoU",
            "scope": "independent_reference",
            "actual": cli_mask_iou,
            "operator": ">=",
            "expected": thresholds["min_binary_mask_iou"],
            "passed": cli_mask_iou >= thresholds["min_binary_mask_iou"],
        },
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "point prompt (CLI float32 vs ONNXRuntime FP32)",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_pt_overlay,
            "reference": ref_pt_overlay,
            "checks": pt_checks,
        },
    )

    bx_checks = [
        {
            "name": "box_iou_max_abs",
            "label": "Box prompt IoU max abs diff",
            "scope": "independent_reference",
            "actual": sdk_bx_iou_diff,
            "operator": "<=",
            "expected": thresholds["max_iou_abs_diff"],
            "passed": sdk_bx_iou_diff <= thresholds["max_iou_abs_diff"],
        },
        {
            "name": "box_logit_max_abs",
            "label": "Box prompt mask logit max abs diff",
            "scope": "independent_reference",
            "actual": sdk_bx_logit_max,
            "operator": "<=",
            "expected": thresholds["max_mask_logit_abs_diff"],
            "passed": sdk_bx_logit_max <= thresholds["max_mask_logit_abs_diff"],
        },
        {
            "name": "box_logit_mean_abs",
            "label": "Box prompt mask logit mean abs diff",
            "scope": "independent_reference",
            "actual": sdk_bx_logit_mean,
            "operator": "<=",
            "expected": thresholds["mean_mask_logit_abs_diff"],
            "passed": sdk_bx_logit_mean <= thresholds["mean_mask_logit_abs_diff"],
        },
        {
            "name": "box_binary_mask_iou",
            "label": "Box prompt best binary mask IoU",
            "scope": "independent_reference",
            "actual": sdk_bx_mask_iou,
            "operator": ">=",
            "expected": thresholds["min_binary_mask_iou"],
            "passed": sdk_bx_mask_iou >= thresholds["min_binary_mask_iou"],
        },
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "box prompt (C/C++ SDK float32 vs ONNXRuntime FP32)",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_bx_overlay,
            "reference": ref_bx_overlay,
            "checks": bx_checks,
        },
    )

    native_sdk_pt_overlay = _render_mask_overlay(
        image_path,
        c_pt_masks[best_pt_idx],
        tmp_path / "native_sdk_point_overlay.png",
        point_xy=(point_x, point_y),
    )
    ref_sdk_pt_overlay = _render_mask_overlay(
        image_path,
        ref_pt_f32_masks[best_pt_idx],
        tmp_path / "reference_sdk_point_overlay.png",
        point_xy=(point_x, point_y),
    )
    sdk_pt_checks = [
        {
            "name": "sdk_point_iou_max_abs",
            "label": "SDK point prompt IoU max abs diff",
            "scope": "independent_reference",
            "actual": sdk_pt_iou_diff,
            "operator": "<=",
            "expected": thresholds["max_iou_abs_diff"],
            "passed": sdk_pt_iou_diff <= thresholds["max_iou_abs_diff"],
        },
        {
            "name": "sdk_point_logit_max_abs",
            "label": "SDK point prompt mask logit max abs diff",
            "scope": "independent_reference",
            "actual": sdk_pt_logit_max,
            "operator": "<=",
            "expected": thresholds["max_mask_logit_abs_diff"],
            "passed": sdk_pt_logit_max <= thresholds["max_mask_logit_abs_diff"],
        },
        {
            "name": "sdk_point_logit_mean_abs",
            "label": "SDK point prompt mask logit mean abs diff",
            "scope": "independent_reference",
            "actual": sdk_pt_logit_mean,
            "operator": "<=",
            "expected": thresholds["mean_mask_logit_abs_diff"],
            "passed": sdk_pt_logit_mean <= thresholds["mean_mask_logit_abs_diff"],
        },
        {
            "name": "sdk_point_binary_mask_iou",
            "label": "SDK point prompt best binary mask IoU",
            "scope": "independent_reference",
            "actual": sdk_pt_mask_iou,
            "operator": ">=",
            "expected": thresholds["min_binary_mask_iou"],
            "passed": sdk_pt_mask_iou >= thresholds["min_binary_mask_iou"],
        },
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "point prompt (C/C++ SDK float32 vs ONNXRuntime FP32)",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_sdk_pt_overlay,
            "reference": ref_sdk_pt_overlay,
            "checks": sdk_pt_checks,
        },
    )

    for check in pt_checks + sdk_pt_checks + bx_checks:
        assert check["passed"], (
            f"{check['label']} failed: {check['actual']} {check['operator']} {check['expected']}"
        )
    assert cpp_pt["iou_scores"] == c_pt["iou_scores"]
    assert cpp_bx["iou_scores"] == c_bx["iou_scores"]
