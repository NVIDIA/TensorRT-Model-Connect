# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, CLI, C/C++ SDK, and official-reference E2E for edgetam_video."""

from __future__ import annotations

import base64
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import mark_loaded, record_evidence

FAMILY = "edgetam_video"
TASKS = frozenset(
    {
        "frames_points_to_mask_tracks",
        "frames_box_to_mask_tracks",
        "frames_mask_to_mask_tracks",
    }
)
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
THRESHOLD_ROOT = TEST_ROOT / "thresholds"
ASSET_IMAGE = TEST_ROOT / "data" / "test_img.png"
UNMATCHED = "unmatched-testcase-selection"


def _manifest_value(container: dict, key: str, kinds: tuple[type, ...]):
    value = container[key]
    if isinstance(value, bool) or not isinstance(value, kinds):
        names = " or ".join(kind.__name__ for kind in kinds)
        raise TypeError(f"{FAMILY} manifest {key} must be a JSON {names}, not {value!r}")
    return value


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = _manifest_value(case, "name", (str,))
            assert name not in result
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()


def _filters(config) -> tuple[set[str], set[str]]:
    model_filters = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcase_filters = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    return model_filters, testcase_filters


def _family_tokens() -> set[str]:
    return {
        FAMILY,
        *(manifest["name"] for _, manifest, _ in CASES.values()),
        *CASES,
    }


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters, testcase_filters = _filters(config)
    if not model_filters and not testcase_filters:
        return sorted(CASES), False
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or manifest["name"] in model_filters
        )
        if model_match and (not testcase_filters or name in testcase_filters):
            selected.append(name)
    only_this_family = bool(model_filters) and model_filters <= _family_tokens()
    if only_this_family and not selected:
        raise pytest.UsageError(
            f"the E2E selection names {FAMILY}, but --e2e-testcase "
            f"{', '.join(sorted(testcase_filters))} matches none of its cases: "
            f"{', '.join(sorted(CASES))}"
        )
    return sorted(selected), True


def _collect_item_case_and_models(item) -> tuple[set[str], set[str]]:
    cases: set[str] = set()
    models: set[str] = set()
    fspath = str(getattr(item, "fspath", "") or "")
    parts = Path(fspath).parts
    if "families" in parts:
        f_idx = parts.index("families")
        if f_idx + 1 < len(parts):
            models.add(parts[f_idx + 1])
    callspec = getattr(item, "callspec", None)
    params = getattr(callspec, "params", {}) if callspec is not None else {}
    cname = params.get("case_name")
    if isinstance(cname, str) and cname != UNMATCHED:
        cases.add(cname)
        models.add(cname)
    case_rec = params.get("case")
    if isinstance(case_rec, dict):
        rec_name = case_rec.get("name")
        if isinstance(rec_name, str) and rec_name != UNMATCHED:
            cases.add(rec_name)
            models.add(rec_name)
    man_rec = params.get("manifest")
    if isinstance(man_rec, dict):
        for k in ("family", "name"):
            mv = man_rec.get(k)
            if isinstance(mv, str):
                models.add(mv)
    return cases, models


def _resolve_unmatched(request) -> None:
    model_filters, wanted = _filters(request.config)
    matched = False
    for item in request.session.items:
        if item.get_closest_marker("skip") is not None:
            continue
        fspath = Path(str(getattr(item, "fspath", "") or ""))
        if fspath.name != "test_e2e.py":
            continue
        item_cases, item_models = _collect_item_case_and_models(item)
        if not item_cases:
            continue
        if model_filters and not (model_filters & item_models):
            continue
        if wanted and not (wanted & item_cases):
            continue
        matched = True
        break
    if matched:
        label = ", ".join(sorted(wanted or model_filters))
        pytest.skip(f"another collected family owns E2E selection {label}")
    pytest.fail(
        f"E2E selection (--e2e-model {sorted(model_filters)}, --e2e-testcase {sorted(wanted)}) "
        f"matches no collected E2E case; {FAMILY} has {', '.join(sorted(CASES))}"
    )


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        names, enabled = _selected_cases(metafunc.config)
        model_filters, testcase_filters = _filters(metafunc.config)
        named = bool(model_filters & _family_tokens())
        parameters = names
        if enabled and not names and ((testcase_filters and not model_filters) or named):
            parameters = names = [UNMATCHED]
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
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
            token=False,
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires cached checkpoint {manifest['hf_id']} @ {manifest.get('hf_revision')}"
        ) from error
    return Path(snapshot)


def _runtime_paths() -> tuple[Path, Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    native_build = _required_path(
        os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR"
    )
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    assert (runtime_root / f"libtrtmc_cli_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    return binary, runtime_root, native_build


def _prepare_pan_clip(
    out_dir: Path,
) -> tuple[list[Path], np.ndarray, tuple[float, float], tuple[float, float, float, float]]:
    """Cut a 4-frame camera pan over the vehicle in test_img.png and save exact fed PNGs."""
    assert ASSET_IMAGE.is_file(), f"missing asset {ASSET_IMAGE}"
    full = np.asarray(Image.open(ASSET_IMAGE).convert("RGB"), dtype=np.uint8)
    full_h, full_w, _ = full.shape
    crop_h = min(320, full_h - 30)
    crop_w = min(448, full_w - 60)
    # Vehicle sits around columns 260..639, rows 60..381 in the shared photograph.
    # Shifting the crop window right/down makes the vehicle translate left/up across frames.
    base_y = max(0, min(50, full_h - crop_h - 18))
    base_x = max(0, min(180, full_w - crop_w - 54))
    step_y, step_x = 6, 18

    frames: list[np.ndarray] = []
    paths: list[Path] = []
    for idx in range(4):
        y0 = base_y + idx * step_y
        x0 = base_x + idx * step_x
        crop = np.ascontiguousarray(full[y0 : y0 + crop_h, x0 : x0 + crop_w])
        frame_path = out_dir / f"input_frame_{idx}.png"
        Image.fromarray(crop).save(frame_path)
        frames.append(np.asarray(Image.open(frame_path).convert("RGB"), dtype=np.uint8))
        paths.append(frame_path)

    clip_u8 = np.stack(frames, axis=0)
    # Prompt coordinates of the vehicle in frame 0 (crop-local pixel coordinates)
    car_x1 = float(max(0, 260 - base_x))
    car_y1 = float(max(0, 60 - base_y))
    car_x2 = float(min(crop_w - 1, 639 - base_x))
    car_y2 = float(min(crop_h - 1, 381 - base_y))
    pt_xy = (0.5 * (car_x1 + car_x2), 0.5 * (car_y1 + car_y2))
    box_xyxy = (car_x1, car_y1, car_x2, car_y2)
    return paths, clip_u8, pt_xy, box_xyxy


def _render_track_strip(
    clip_u8: np.ndarray,
    masks_bool: np.ndarray,
    out_path: Path,
    *,
    prompt_point: tuple[float, float] | None = None,
    prompt_box: tuple[float, float, float, float] | None = None,
) -> Path:
    num_f, h, w, _ = clip_u8.shape
    gap = 6
    canvas = Image.new("RGB", (num_f * w + (num_f - 1) * gap, h), (24, 24, 24))
    for idx in range(num_f):
        frame = clip_u8[idx].astype(np.float32).copy()
        fg = masks_bool[idx]
        tint = np.array([30.0, 210.0, 90.0], dtype=np.float32)
        frame[fg] = 0.52 * frame[fg] + 0.48 * tint
        tile = Image.fromarray(np.clip(np.round(frame), 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(tile)
        if idx == 0 and prompt_box is not None:
            draw.rectangle(prompt_box, outline=(255, 220, 30), width=3)
        if idx == 0 and prompt_point is not None:
            px, py = prompt_point
            r = 5
            draw.ellipse(
                (px - r, py - r, px + r, py + r),
                fill=(255, 50, 50),
                outline=(255, 255, 255),
                width=2,
            )
        canvas.paste(tile, (idx * (w + gap), 0))
    canvas.save(out_path)
    return out_path


def _env(runtime_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        v for v in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if v
    )
    return env


def _run_cli_track(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    frame_paths: list[Path],
    extra_args: list[str],
    expected_task: str,
    shape: tuple[int, int, int],
) -> tuple[dict, np.ndarray]:
    cmd = [
        str(binary),
        FAMILY,
        "track",
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        "--include-logits-b64",
    ]
    for fp in frame_paths:
        cmd.extend(["--frame", str(fp)])
    cmd.extend(extra_args)
    proc = subprocess.run(
        cmd, check=True, capture_output=True, text=True, env=_env(runtime_root), timeout=1800
    )
    assert proc.stdout.endswith("\n") and "\n" not in proc.stdout[:-1], (
        "CLI JSON output must be a single line ending with one newline"
    )
    meta = json.loads(proc.stdout)
    assert meta["family"] == FAMILY
    assert meta["task"] == expected_task
    assert (meta["frame_height"], meta["frame_width"]) == (shape[1], shape[2])
    assert len(meta["frames"]) == shape[0]
    for fr in meta["frames"]:
        assert fr["object_ids"] == [1] and len(fr["tracker_scores"]) == 1
    b64_str = meta.pop("logits_b64")
    assert isinstance(b64_str, str) and len(b64_str) % 4 == 0
    logits_raw = base64.b64decode(b64_str, validate=True)
    logits = np.frombuffer(logits_raw, dtype=np.float32).copy().reshape(shape)
    return meta, logits


def _run_sdk_consumer(
    exe: Path,
    runtime_root: Path,
    bundle: Path,
    frames_raw: Path,
    num_frames: int,
    h: int,
    w: int,
    mode: str,
    prompt_arg: str,
    _unused_logits_path: Path,
    *,
    extra_args: list[str] | None = None,
) -> tuple[dict, np.ndarray]:
    assert exe.is_file(), f"missing SDK consumer executable: {exe}"
    proc = subprocess.run(
        [
            str(exe),
            str(bundle),
            str(runtime_root),
            str(frames_raw),
            str(num_frames),
            str(h),
            str(w),
            mode,
            prompt_arg,
            *(extra_args or []),
        ],
        check=True,
        capture_output=True,
        env=_env(runtime_root),
        timeout=1800,
    )
    nl = proc.stdout.find(b"\n")
    assert nl > 0, f"missing JSON header newline from {exe.name}"
    meta = json.loads(proc.stdout[:nl].decode("utf-8"))
    payload = proc.stdout[nl + 1 :]
    expected_bytes = num_frames * h * w * 4
    assert len(payload) == expected_bytes, (
        f"expected {expected_bytes} logit bytes from {exe.name}, got {len(payload)}"
    )
    return meta, np.frombuffer(payload, dtype=np.float32).copy().reshape((num_frames, h, w))


def _reference_tracks(
    model_dir: Path,
    clip_u8: np.ndarray,
    clip_f32_a: np.ndarray,
    clip_f32_b: np.ndarray,
    pt_xy: tuple[float, float],
    box_xyxy: tuple[float, float, float, float],
    prior_mask_u8: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    import torch
    from transformers import EdgeTamVideoModel, Sam2VideoProcessor, TimmWrapperConfig
    from transformers.models.edgetam.configuration_edgetam import EdgeTamVisionConfig

    orig_vision_init = EdgeTamVisionConfig.__init__

    def _offline_vision_init(self, backbone_config=None, *args, **kwargs):
        if backbone_config is None:
            backbone_config = TimmWrapperConfig(
                architecture="repvit_m1",
                do_pooling=False,
                model_args={"in_chans": 3, "features_only": True, "out_indices": [0, 1, 2, 3]},
            )
        return orig_vision_init(self, backbone_config=backbone_config, *args, **kwargs)

    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    EdgeTamVisionConfig.__init__ = _offline_vision_init
    try:
        # Sam2VideoProcessor defaults to CPU resampling (ATen Pillow-SIMD uint8 and separable float32
        # antialias kernels); running the 13.9M-parameter reference on CPU keeps both video/mask
        # resampling and eager float32 arithmetic free of CUDA TF32/texture-interpolation drift.
        device = "cpu"
        processor = Sam2VideoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        model = EdgeTamVideoModel.from_pretrained(
            str(model_dir),
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="eager",
        ).to(device=device, dtype=torch.float32)
        model.eval()

        num_f, h, w, _ = clip_u8.shape
        results: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        def collect_forward(session) -> tuple[np.ndarray, np.ndarray]:
            logits_list = []
            scores_list = []
            for out in model.propagate_in_video_iterator(session):
                up = processor.post_process_masks(
                    [out.pred_masks.detach().cpu()],
                    original_sizes=[[h, w]],
                    binarize=False,
                )[0]
                logits_list.append(up.squeeze(0).squeeze(0).numpy().astype(np.float32))
                scores_list.append(
                    float(out.object_score_logits.detach().cpu().reshape(-1)[0].item())
                )
            return np.stack(logits_list, axis=0), np.asarray(scores_list, dtype=np.float32)

        with torch.inference_mode():
            # 1. Point track (forward from frame 0)
            s_pt = processor.init_video_session(
                video=clip_u8,
                inference_device=device,
                processing_device="cpu",
                dtype=torch.float32,
            )
            processor.add_inputs_to_inference_session(
                s_pt,
                frame_idx=0,
                obj_ids=1,
                input_points=[[[[pt_xy[0], pt_xy[1]]]]],
                input_labels=[[[1]]],
            )
            model(s_pt, frame_idx=0)
            results["point"] = collect_forward(s_pt)

            # 2. Box track (forward from frame 0)
            s_box = processor.init_video_session(
                video=clip_u8,
                inference_device=device,
                processing_device="cpu",
                dtype=torch.float32,
            )
            processor.add_inputs_to_inference_session(
                s_box,
                frame_idx=0,
                obj_ids=1,
                input_boxes=[[[box_xyxy[0], box_xyxy[1], box_xyxy[2], box_xyxy[3]]]],
            )
            model(s_box, frame_idx=0)
            results["box"] = collect_forward(s_box)

            # 2b. Non-byte-grid Float32 [0, 1] box tracks (do_rescale=False) for both sub-byte clips
            mean_t = torch.tensor(processor.video_processor.image_mean, dtype=torch.float32).view(
                1, 3, 1, 1
            )
            std_t = torch.tensor(processor.video_processor.image_std, dtype=torch.float32).view(
                1, 3, 1, 1
            )
            for key_name, clip_f32 in (("float_box_a", clip_f32_a), ("float_box_b", clip_f32_b)):
                s_f32 = processor.init_video_session(
                    video=torch.from_numpy(clip_f32).permute(0, 3, 1, 2),
                    inference_device=device,
                    processing_device="cpu",
                    dtype=torch.float32,
                )
                f32_t = torch.from_numpy(clip_f32).permute(0, 3, 1, 2)
                f32_rsz = torch.nn.functional.interpolate(
                    f32_t,
                    size=(model.config.image_size, model.config.image_size),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                f32_norm = (f32_rsz - mean_t) / std_t
                for f_i in range(num_f):
                    s_f32.processed_frames[f_i] = f32_norm[f_i]
                processor.add_inputs_to_inference_session(
                    s_f32,
                    frame_idx=0,
                    obj_ids=1,
                    input_boxes=[[[box_xyxy[0], box_xyxy[1], box_xyxy[2], box_xyxy[3]]]],
                )
                model(s_f32, frame_idx=0)
                results[key_name] = collect_forward(s_f32)

            # 3. Binary mask track (forward from frame 0)
            s_mask = processor.init_video_session(
                video=clip_u8,
                inference_device=device,
                processing_device="cpu",
                dtype=torch.float32,
            )
            processor.add_inputs_to_inference_session(
                s_mask,
                frame_idx=0,
                obj_ids=1,
                input_masks=torch.from_numpy(prior_mask_u8 > 0),
            )
            model(s_mask, frame_idx=0)
            results["mask"] = collect_forward(s_mask)

            # 4. Backward propagation from last frame (frame 3 -> 0)
            s_rev = processor.init_video_session(
                video=clip_u8,
                inference_device=device,
                processing_device="cpu",
                dtype=torch.float32,
            )
            last_x = box_xyxy[0] - 3 * 18.0
            last_y = box_xyxy[1] - 3 * 6.0
            last_x2 = box_xyxy[2] - 3 * 18.0
            last_y2 = box_xyxy[3] - 3 * 6.0
            processor.add_inputs_to_inference_session(
                s_rev,
                frame_idx=num_f - 1,
                obj_ids=1,
                input_boxes=[
                    [[max(0.0, last_x), max(0.0, last_y), max(8.0, last_x2), max(8.0, last_y2)]]
                ],
            )
            model(s_rev, frame_idx=num_f - 1)
            rev_logits = []
            rev_scores = []
            for out in model.propagate_in_video_iterator(
                s_rev, start_frame_idx=num_f - 1, reverse=True
            ):
                up = processor.post_process_masks(
                    [out.pred_masks.detach().cpu()],
                    original_sizes=[[h, w]],
                    binarize=False,
                )[0]
                rev_logits.append(up.squeeze(0).squeeze(0).numpy().astype(np.float32))
                rev_scores.append(
                    float(out.object_score_logits.detach().cpu().reshape(-1)[0].item())
                )
            results["backward"] = (
                np.stack(rev_logits, axis=0),
                np.asarray(rev_scores, dtype=np.float32),
            )

        return results
    finally:
        EdgeTamVisionConfig.__init__ = orig_vision_init
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def _metrics(
    native_logits: np.ndarray,
    ref_logits: np.ndarray,
    native_scores: np.ndarray,
    ref_scores: np.ndarray,
) -> dict[str, float]:
    assert native_logits.ndim == 3 and native_logits.shape == ref_logits.shape
    num_f = native_logits.shape[0]
    assert native_scores.shape == (num_f,) and ref_scores.shape == (num_f,)
    assert np.all(np.isfinite(native_logits)), "native mask logits contain non-finite values"
    assert np.all(np.isfinite(ref_logits)), "reference mask logits contain non-finite values"
    assert np.all(np.isfinite(native_scores)), "native tracker scores contain non-finite values"
    assert np.all(np.isfinite(ref_scores)), "reference tracker scores contain non-finite values"

    frame_ious: list[float] = []
    frame_cosines: list[float] = []
    frame_mean_abs: list[float] = []
    frame_fg_ratios: list[float] = []
    for idx in range(num_f):
        nl = native_logits[idx]
        rl = ref_logits[idx]
        nb = nl > 0.0
        rb = rl > 0.0
        inter = int(np.logical_and(nb, rb).sum())
        union = int(np.logical_or(nb, rb).sum())
        frame_ious.append(1.0 if union == 0 else float(inter) / float(union))
        nf = nl.astype(np.float64).ravel()
        rf = rl.astype(np.float64).ravel()
        denom = float(np.linalg.norm(nf) * np.linalg.norm(rf))
        frame_cosines.append(1.0 if denom == 0.0 else float(np.dot(nf, rf) / denom))
        frame_mean_abs.append(float(np.mean(np.abs(nf - rf))))
        frame_fg_ratios.append(float(nb.mean()))

    return {
        "iou": float(min(frame_ious)),
        "cosine": float(min(frame_cosines)),
        "mean_abs": float(max(frame_mean_abs)),
        "score_diff": float(
            np.max(np.abs(native_scores.astype(np.float64) - ref_scores.astype(np.float64)))
        ),
        "min_fg_ratio": float(min(frame_fg_ratios)),
        "max_fg_ratio": float(max(frame_fg_ratios)),
    }


def test_e2e(case_name: str, request, tmp_path: Path) -> None:
    if case_name == UNMATCHED:
        _resolve_unmatched(request)
        return

    _, manifest, case = CASES[case_name]
    thresholds = json.loads((THRESHOLD_ROOT / f"{case_name}.json").read_text(encoding="utf-8"))[
        "threshold_overrides"
    ]
    model_dir = _model_dir(manifest)
    binary, runtime_root, native_build = _runtime_paths()

    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            tensor_parallel_size=_manifest_value(manifest, "tensor_parallel_size", (int,)),
        )
    )
    assert bundle.is_file()
    cpp_exe = native_build / f"test_{FAMILY}_sdk_cpp"
    load_proc = subprocess.run(
        [str(cpp_exe), str(bundle), str(runtime_root), "load_only"],
        check=True,
        capture_output=True,
        text=True,
        env=_env(runtime_root),
        timeout=600,
    )
    assert json.loads(load_proc.stdout) == {"consumer": "cpp", "loaded": True}
    mark_loaded()

    frame_paths, clip_u8, pt_xy, box_xyxy = _prepare_pan_clip(tmp_path)
    num_f, h, w, _ = clip_u8.shape
    frames_raw = tmp_path / "frames_u8.raw"
    clip_u8.tofile(frames_raw)

    # Run CLI point prompt
    pt_arg = f"{pt_xy[0]:.2f},{pt_xy[1]:.2f},1"
    cli_pt_meta, cli_pt_logits = _run_cli_track(
        binary,
        runtime_root,
        bundle,
        frame_paths,
        ["--point", pt_arg],
        "frames_points_to_mask_tracks",
        (num_f, h, w),
    )
    cli_pt_scores = np.asarray(
        [f["tracker_scores"][0] for f in cli_pt_meta["frames"]], dtype=np.float32
    )

    # Run CLI box prompt
    box_arg = f"{box_xyxy[0]:.2f},{box_xyxy[1]:.2f},{box_xyxy[2]:.2f},{box_xyxy[3]:.2f}"
    cli_box_meta, cli_box_logits = _run_cli_track(
        binary,
        runtime_root,
        bundle,
        frame_paths,
        ["--box", box_arg],
        "frames_box_to_mask_tracks",
        (num_f, h, w),
    )
    cli_box_scores = np.asarray(
        [f["tracker_scores"][0] for f in cli_box_meta["frames"]], dtype=np.float32
    )

    # Build binary mask prompt from frame-0 box segmentation (non-empty vehicle silhouette)
    prior_mask_u8 = ((cli_box_logits[0] > 0.0).astype(np.uint8)) * 255
    assert 0.05 < float((prior_mask_u8 > 0).mean()) < 0.85, "vehicle mask must be non-trivial"
    mask_png = tmp_path / "prompt_mask.png"
    Image.fromarray(prior_mask_u8, mode="L").save(mask_png)
    mask_raw = tmp_path / "prompt_mask_01.raw"
    (prior_mask_u8 > 0).astype(np.uint8).tofile(mask_raw)

    cli_mask_meta, cli_mask_logits = _run_cli_track(
        binary,
        runtime_root,
        bundle,
        frame_paths,
        ["--mask", str(mask_png)],
        "frames_mask_to_mask_tracks",
        (num_f, h, w),
    )
    cli_mask_scores = np.asarray(
        [f["tracker_scores"][0] for f in cli_mask_meta["frames"]], dtype=np.float32
    )

    # 16-bit PNG binary mask stored as 0/1 values (high byte 0, low byte 1) and low-valued RGB (0, 0, 1)
    # mask must both match the 8-bit mask (frames, scores, and logits) without grayscale-rounding to 0.
    mask16_png = tmp_path / "prompt_mask_16bit_01.png"
    Image.fromarray((prior_mask_u8 > 0).astype(np.uint16)).save(mask16_png)
    cli_mask16_meta, cli_mask16_logits = _run_cli_track(
        binary,
        runtime_root,
        bundle,
        frame_paths,
        ["--mask", str(mask16_png)],
        "frames_mask_to_mask_tracks",
        (num_f, h, w),
    )
    assert cli_mask16_meta == cli_mask_meta
    np.testing.assert_array_equal(cli_mask16_logits, cli_mask_logits)

    rgb_low_mask = np.zeros((h, w, 3), dtype=np.uint8)
    rgb_low_mask[:, :, 2] = (prior_mask_u8 > 0).astype(np.uint8)
    mask_rgb_png = tmp_path / "prompt_mask_rgb_001.png"
    Image.fromarray(rgb_low_mask, mode="RGB").save(mask_rgb_png)
    cli_mask_rgb_meta, cli_mask_rgb_logits = _run_cli_track(
        binary,
        runtime_root,
        bundle,
        frame_paths,
        ["--mask", str(mask_rgb_png)],
        "frames_mask_to_mask_tracks",
        (num_f, h, w),
    )
    assert cli_mask_rgb_meta == cli_mask_meta
    np.testing.assert_array_equal(cli_mask_rgb_logits, cli_mask_logits)

    # Run CLI backward propagation from frame 3 -> 0
    last_box_arg = (
        f"{max(0.0, box_xyxy[0] - 54.0):.2f},{max(0.0, box_xyxy[1] - 18.0):.2f},"
        f"{max(8.0, box_xyxy[2] - 54.0):.2f},{max(8.0, box_xyxy[3] - 18.0):.2f}"
    )
    cli_rev_meta, cli_rev_logits = _run_cli_track(
        binary,
        runtime_root,
        bundle,
        frame_paths,
        ["--prompt-frame", str(num_f - 1), "--box", last_box_arg, "--direction", "backward"],
        "frames_box_to_mask_tracks",
        (num_f, h, w),
    )
    assert [f["frame_index"] for f in cli_rev_meta["frames"]] == [3, 2, 1, 0]
    cli_rev_scores = np.asarray(
        [f["tracker_scores"][0] for f in cli_rev_meta["frames"]], dtype=np.float32
    )

    # Run C and C++ public SDK consumers across all 3 tasks and assert exact agreement with CLI
    c_exe = native_build / f"test_{FAMILY}_sdk_c"
    cpp_exe = native_build / f"test_{FAMILY}_sdk_cpp"
    sdk_diffs: dict[str, tuple[float, float, float, float]] = {}
    for mode, label_key, arg, cli_logits, cli_scores in (
        ("point", "point_track", f"{pt_xy[0]:.2f},{pt_xy[1]:.2f}", cli_pt_logits, cli_pt_scores),
        ("box", "box_track", box_arg, cli_box_logits, cli_box_scores),
        ("mask", "mask_track", str(mask_raw), cli_mask_logits, cli_mask_scores),
    ):
        c_meta, c_logits = _run_sdk_consumer(
            c_exe,
            runtime_root,
            bundle,
            frames_raw,
            num_f,
            h,
            w,
            mode,
            arg,
            tmp_path / f"c_{mode}.f32",
        )
        cpp_meta, cpp_logits = _run_sdk_consumer(
            cpp_exe,
            runtime_root,
            bundle,
            frames_raw,
            num_f,
            h,
            w,
            mode,
            arg,
            tmp_path / f"cpp_{mode}.f32",
        )
        np.testing.assert_array_equal(c_logits, cli_logits)
        np.testing.assert_array_equal(cpp_logits, cli_logits)
        c_scores = np.asarray(c_meta["scores"], dtype=np.float32)
        cpp_scores = np.asarray(cpp_meta["scores"], dtype=np.float32)
        assert c_scores.shape == (num_f,) and cpp_scores.shape == (num_f,)
        c_logit_diff = float(np.max(np.abs(c_logits - cli_logits)))
        cpp_logit_diff = float(np.max(np.abs(cpp_logits - cli_logits)))
        c_score_diff = float(np.max(np.abs(c_scores - cli_scores)))
        cpp_score_diff = float(np.max(np.abs(cpp_scores - cli_scores)))
        sdk_diffs[label_key] = (c_logit_diff, c_score_diff, cpp_logit_diff, cpp_score_diff)
        np.testing.assert_allclose(c_scores, cli_scores, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(cpp_scores, cli_scores, rtol=0.0, atol=1e-5)

    # Also verify non-byte-grid Float32 [0, 1] frames through the C++17 SDK: two sub-byte-shifted clips
    # inside the same uint8 bin (both truncating and rounding-to-nearest to the same byte) produce
    # distinct outputs and match the float32 PyTorch reference within the case error bounds.
    base_u8 = np.minimum(clip_u8, 254).astype(np.float32)
    clip_f32_a = ((base_u8 + 0.15) / 255.0).astype(np.float32)
    clip_f32_b = ((base_u8 + 0.35) / 255.0).astype(np.float32)
    assert np.array_equal(np.floor(clip_f32_a * 255.0), np.floor(clip_f32_b * 255.0))
    assert np.array_equal(np.rint(clip_f32_a * 255.0), np.rint(clip_f32_b * 255.0))
    f32_a_raw = tmp_path / "frames_f32_a.raw"
    f32_b_raw = tmp_path / "frames_f32_b.raw"
    clip_f32_a.tofile(f32_a_raw)
    clip_f32_b.tofile(f32_b_raw)
    cpp_f32_a_meta, cpp_f32_a_logits = _run_sdk_consumer(
        cpp_exe,
        runtime_root,
        bundle,
        f32_a_raw,
        num_f,
        h,
        w,
        "box",
        box_arg,
        tmp_path / "cpp_f32_a.f32",
        extra_args=["--float32"],
    )
    cpp_f32_b_meta, cpp_f32_b_logits = _run_sdk_consumer(
        cpp_exe,
        runtime_root,
        bundle,
        f32_b_raw,
        num_f,
        h,
        w,
        "box",
        box_arg,
        tmp_path / "cpp_f32_b.f32",
        extra_args=["--float32"],
    )
    assert not np.array_equal(cpp_f32_a_logits, cpp_f32_b_logits), (
        "Float32 SDK path must preserve sub-byte input differences"
    )
    cpp_f32_a_scores = np.asarray(cpp_f32_a_meta["scores"], dtype=np.float32)
    cpp_f32_b_scores = np.asarray(cpp_f32_b_meta["scores"], dtype=np.float32)

    # Run official Hugging Face reference
    parsed_pt = tuple(float(x) for x in f"{pt_xy[0]:.2f},{pt_xy[1]:.2f}".split(","))
    parsed_box = tuple(float(x) for x in box_arg.split(","))
    parsed_last_box = tuple(float(x) for x in last_box_arg.split(","))
    for meta in (cli_pt_meta, cli_box_meta, cli_mask_meta):
        assert [f["frame_index"] for f in meta["frames"]] == [0, 1, 2, 3]
    ref = _reference_tracks(
        model_dir, clip_u8, clip_f32_a, clip_f32_b, parsed_pt, parsed_box, prior_mask_u8
    )

    pt_m = _metrics(cli_pt_logits, ref["point"][0], cli_pt_scores, ref["point"][1])
    box_m = _metrics(cli_box_logits, ref["box"][0], cli_box_scores, ref["box"][1])
    f32_a_m = _metrics(
        cpp_f32_a_logits, ref["float_box_a"][0], cpp_f32_a_scores, ref["float_box_a"][1]
    )
    f32_b_m = _metrics(
        cpp_f32_b_logits, ref["float_box_b"][0], cpp_f32_b_scores, ref["float_box_b"][1]
    )
    for tag, fm in (("A", f32_a_m), ("B", f32_b_m)):
        assert fm["iou"] >= thresholds["mask_iou_min"], f"Float32 SDK {tag} IoU {fm['iou']:.6f}"
        assert fm["cosine"] >= thresholds["logit_cosine_min"], (
            f"Float32 SDK {tag} cosine {fm['cosine']:.8f}"
        )
        assert fm["mean_abs"] <= thresholds["logit_mean_abs_max"], (
            f"Float32 SDK {tag} mean_abs {fm['mean_abs']:.6f}"
        )
        assert fm["score_diff"] <= thresholds["score_abs_max"], (
            f"Float32 SDK {tag} score_diff {fm['score_diff']:.6f}"
        )
        assert fm["min_fg_ratio"] >= 0.05 and fm["max_fg_ratio"] <= 0.85, (
            f"Float32 SDK {tag} fg_ratio out of bounds: {fm}"
        )
    mask_m = _metrics(cli_mask_logits, ref["mask"][0], cli_mask_scores, ref["mask"][1])
    rev_m = _metrics(cli_rev_logits, ref["backward"][0], cli_rev_scores, ref["backward"][1])

    # Render visual evidence strips from the exact fed frames and actual outputs
    input_strip = _render_track_strip(
        clip_u8,
        np.zeros((num_f, h, w), dtype=bool),
        tmp_path / "input_pan_strip.png",
        prompt_point=parsed_pt,
        prompt_box=parsed_box,
    )
    native_pt_strip = _render_track_strip(
        clip_u8,
        cli_pt_logits > 0.0,
        tmp_path / "native_point_track.png",
        prompt_point=parsed_pt,
    )
    ref_pt_strip = _render_track_strip(
        clip_u8,
        ref["point"][0] > 0.0,
        tmp_path / "reference_point_track.png",
        prompt_point=parsed_pt,
    )
    native_box_strip = _render_track_strip(
        clip_u8,
        cli_box_logits > 0.0,
        tmp_path / "native_box_track.png",
        prompt_box=parsed_box,
    )
    ref_box_strip = _render_track_strip(
        clip_u8,
        ref["box"][0] > 0.0,
        tmp_path / "reference_box_track.png",
        prompt_box=parsed_box,
    )
    native_mask_strip = _render_track_strip(
        clip_u8,
        cli_mask_logits > 0.0,
        tmp_path / "native_mask_track.png",
    )
    ref_mask_strip = _render_track_strip(
        clip_u8,
        ref["mask"][0] > 0.0,
        tmp_path / "reference_mask_track.png",
    )
    clip_rev_u8 = np.ascontiguousarray(clip_u8[::-1])
    native_rev_strip = _render_track_strip(
        clip_rev_u8,
        cli_rev_logits > 0.0,
        tmp_path / "native_backward_track.png",
        prompt_box=parsed_last_box,
    )
    ref_rev_strip = _render_track_strip(
        clip_rev_u8,
        ref["backward"][0] > 0.0,
        tmp_path / "reference_backward_track.png",
        prompt_box=parsed_last_box,
    )

    native_f32_a_strip = _render_track_strip(
        clip_u8,
        cpp_f32_a_logits > 0.0,
        tmp_path / "native_f32_a_box_track.png",
        prompt_box=parsed_box,
    )
    ref_f32_a_strip = _render_track_strip(
        clip_u8,
        ref["float_box_a"][0] > 0.0,
        tmp_path / "reference_f32_a_box_track.png",
        prompt_box=parsed_box,
    )
    native_f32_b_strip = _render_track_strip(
        clip_u8,
        cpp_f32_b_logits > 0.0,
        tmp_path / "native_f32_b_box_track.png",
        prompt_box=parsed_box,
    )
    ref_f32_b_strip = _render_track_strip(
        clip_u8,
        ref["float_box_b"][0] > 0.0,
        tmp_path / "reference_f32_b_box_track.png",
        prompt_box=parsed_box,
    )

    record_evidence(
        "inputs",
        {
            "clip_strip": input_strip,
            "frame_0": frame_paths[0],
            "frame_1": frame_paths[1],
            "frame_2": frame_paths[2],
            "frame_3": frame_paths[3],
            "float32_clip_a_raw": f32_a_raw,
            "float32_clip_b_raw": f32_b_raw,
            "prompt_mask_frame_0": mask_png,
            "prompt_mask_16bit_frame_0": mask16_png,
            "prompt_mask_rgb_low_frame_0": mask_rgb_png,
            "point_prompt": list(parsed_pt),
            "box_prompt": list(parsed_box),
            "backward_box_prompt_frame_3": list(parsed_last_box),
        },
    )
    record_evidence(
        "native",
        {
            "point_track_overlay": native_pt_strip,
            "box_track_overlay": native_box_strip,
            "mask_track_overlay": native_mask_strip,
            "backward_track_overlay": native_rev_strip,
            "point_scores": cli_pt_scores.tolist(),
            "box_scores": cli_box_scores.tolist(),
            "mask_scores": cli_mask_scores.tolist(),
            "backward_scores": cli_rev_scores.tolist(),
        },
    )
    record_evidence(
        "reference",
        {
            "point_track_overlay": ref_pt_strip,
            "box_track_overlay": ref_box_strip,
            "mask_track_overlay": ref_mask_strip,
            "backward_track_overlay": ref_rev_strip,
            "point_scores": ref["point"][1].tolist(),
            "box_scores": ref["box"][1].tolist(),
            "mask_scores": ref["mask"][1].tolist(),
            "backward_scores": ref["backward"][1].tolist(),
        },
    )
    record_evidence("thresholds", thresholds)

    for label, m, nat_p, ref_p in (
        ("point_track", pt_m, native_pt_strip, ref_pt_strip),
        ("box_track", box_m, native_box_strip, ref_box_strip),
        ("mask_track", mask_m, native_mask_strip, ref_mask_strip),
        ("backward_track", rev_m, native_rev_strip, ref_rev_strip),
        ("float32_sdk_box_a", f32_a_m, native_f32_a_strip, ref_f32_a_strip),
        ("float32_sdk_box_b", f32_b_m, native_f32_b_strip, ref_f32_b_strip),
    ):
        record_evidence(
            "reference_comparison",
            {
                "label": label,
                "scope": "independent_reference",
                "enforced": True,
                "native": nat_p,
                "reference": ref_p,
                "checks": [
                    {
                        "name": "iou",
                        "label": f"{label} worst-frame mask IoU",
                        "scope": "independent_reference",
                        "actual": m["iou"],
                        "operator": ">=",
                        "expected": thresholds["mask_iou_min"],
                        "passed": m["iou"] >= thresholds["mask_iou_min"],
                    },
                    {
                        "name": "cosine",
                        "label": f"{label} worst-frame logit cosine",
                        "scope": "independent_reference",
                        "actual": m["cosine"],
                        "operator": ">=",
                        "expected": thresholds["logit_cosine_min"],
                        "passed": m["cosine"] >= thresholds["logit_cosine_min"],
                    },
                    {
                        "name": "mean_abs_diff",
                        "label": f"{label} worst-frame logit mean abs diff",
                        "scope": "independent_reference",
                        "actual": m["mean_abs"],
                        "operator": "<=",
                        "expected": thresholds["logit_mean_abs_max"],
                        "passed": m["mean_abs"] <= thresholds["logit_mean_abs_max"],
                    },
                    {
                        "name": "score_abs_diff",
                        "label": f"{label} object score max abs diff",
                        "scope": "independent_reference",
                        "actual": m["score_diff"],
                        "operator": "<=",
                        "expected": thresholds["score_abs_max"],
                        "passed": m["score_diff"] <= thresholds["score_abs_max"],
                    },
                    {
                        "name": "min_fg_ratio",
                        "label": f"{label} minimum per-frame foreground ratio",
                        "scope": "contract",
                        "actual": m["min_fg_ratio"],
                        "operator": ">=",
                        "expected": 0.05,
                        "passed": m["min_fg_ratio"] >= 0.05,
                    },
                    {
                        "name": "max_fg_ratio",
                        "label": f"{label} maximum per-frame foreground ratio",
                        "scope": "contract",
                        "actual": m["max_fg_ratio"],
                        "operator": "<=",
                        "expected": 0.85,
                        "passed": m["max_fg_ratio"] <= 0.85,
                    },
                ]
                + (
                    [
                        {
                            "name": "sdk_c_logit_max_abs_diff",
                            "label": f"{label} C SDK vs CLI logit max abs diff",
                            "scope": "contract",
                            "actual": sdk_diffs[label][0],
                            "operator": "<=",
                            "expected": 0.0,
                            "passed": sdk_diffs[label][0] <= 0.0,
                        },
                        {
                            "name": "sdk_c_score_max_abs_diff",
                            "label": f"{label} C SDK vs CLI score max abs diff",
                            "scope": "contract",
                            "actual": sdk_diffs[label][1],
                            "operator": "<=",
                            "expected": 1e-5,
                            "passed": sdk_diffs[label][1] <= 1e-5,
                        },
                        {
                            "name": "sdk_cpp_logit_max_abs_diff",
                            "label": f"{label} C++ SDK vs CLI logit max abs diff",
                            "scope": "contract",
                            "actual": sdk_diffs[label][2],
                            "operator": "<=",
                            "expected": 0.0,
                            "passed": sdk_diffs[label][2] <= 0.0,
                        },
                        {
                            "name": "sdk_cpp_score_max_abs_diff",
                            "label": f"{label} C++ SDK vs CLI score max abs diff",
                            "scope": "contract",
                            "actual": sdk_diffs[label][3],
                            "operator": "<=",
                            "expected": 1e-5,
                            "passed": sdk_diffs[label][3] <= 1e-5,
                        },
                    ]
                    if label in sdk_diffs
                    else []
                )
                + (
                    [
                        {
                            "name": "mask16_logit_max_abs_diff",
                            "label": "16-bit 0/1 PNG mask vs 8-bit mask logit max abs diff",
                            "scope": "contract",
                            "actual": float(np.max(np.abs(cli_mask16_logits - cli_mask_logits))),
                            "operator": "<=",
                            "expected": 0.0,
                            "passed": float(np.max(np.abs(cli_mask16_logits - cli_mask_logits)))
                            <= 0.0,
                        },
                        {
                            "name": "mask_rgb_low_logit_max_abs_diff",
                            "label": "RGB (0,0,1) PNG mask vs 8-bit mask logit max abs diff",
                            "scope": "contract",
                            "actual": float(np.max(np.abs(cli_mask_rgb_logits - cli_mask_logits))),
                            "operator": "<=",
                            "expected": 0.0,
                            "passed": float(np.max(np.abs(cli_mask_rgb_logits - cli_mask_logits)))
                            <= 0.0,
                        },
                    ]
                    if label == "mask_track"
                    else []
                ),
            },
        )

    for label, m in (
        ("point", pt_m),
        ("box", box_m),
        ("mask", mask_m),
        ("backward", rev_m),
    ):
        assert 0.05 <= m["min_fg_ratio"] and m["max_fg_ratio"] <= 0.85, (
            f"{label} per-frame foreground ratio out of range: {m}"
        )
        assert m["iou"] >= thresholds["mask_iou_min"], f"{label} IoU {m['iou']:.6f}"
        assert m["cosine"] >= thresholds["logit_cosine_min"], f"{label} cosine {m['cosine']:.8f}"
        assert m["mean_abs"] <= thresholds["logit_mean_abs_max"], (
            f"{label} mean_abs {m['mean_abs']:.6f}"
        )
        assert m["score_diff"] <= thresholds["score_abs_max"], (
            f"{label} score_diff {m['score_diff']:.6f}"
        )

    native_point_iou = pt_m["iou"]
    reference_point_iou = thresholds["mask_iou_min"]
    assert native_point_iou >= reference_point_iou
