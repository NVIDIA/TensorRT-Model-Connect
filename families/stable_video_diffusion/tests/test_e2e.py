# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native CLI, public SDK and official-pipeline E2E for stable_video_diffusion.

The native runtime draws its noise from the same torch CPU generator stream the
official pipeline uses with ``generator=torch.Generator("cpu").manual_seed(seed)``,
so one seed is one starting point on both sides. The oracle is the official
``StableVideoDiffusionPipeline`` in FP32 (TF32 off). Because the 25-step Euler
sampler amplifies rounding differences between TensorRT tactics, FP16 cases gate
directly on frame fidelity against the official FP32 run (PSNR, plus windowed
SSIM at full size) while recording the official FP16 shortfall (enforced only
where a case threshold declares ``max_mean_psnr_shortfall_vs_official_fp16_db``).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "stable_video_diffusion"
TASKS = frozenset({"initial_image_text_to_video"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
# Config fields a testcase may override; the rest use the pipeline defaults.
CONFIG_OVERRIDES = ("min_guidance_scale", "max_guidance_scale", "fps", "motion_bucket_id",
                    "noise_aug_strength")
DEFAULT_FPS = 7
SSIM_WINDOW = 8
SDK_LANGUAGES = {"c": "C", "cpp": "C++"}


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
# Names that select this family explicitly: the family, its manifests and its cases.
OWN_NAMES = frozenset({FAMILY, *CASES, *(manifest["name"] for _, manifest, _ in CASES.values())})
# Parametrized when only --e2e-testcase selects and it names no case of this family: whether
# another family of the session owns those testcases is known only once collection ends.
UNMATCHED_TESTCASES = "unmatched-testcase-selection"


def _filters(config) -> tuple[set[str], set[str]]:
    """(--e2e-model and --e2e-models-file names, --e2e-testcase names)."""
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


def _collected_cases(items) -> set[str]:
    """The E2E cases collected in this session: of every ``test_*e2e`` item, its ``case_name``
    parameter or the ``name`` of its ``case`` parameter, the two forms families parametrize.
    ``UNMATCHED_TESTCASES`` is a placeholder, not a case."""
    cases = set()
    for item in items:
        if not re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or ""):
            continue
        parameters = getattr(getattr(item, "callspec", None), "params", {})
        if "case_name" in parameters:
            cases.add(str(parameters["case_name"]))
        elif isinstance(parameters.get("case"), dict) and "name" in parameters["case"]:
            cases.add(str(parameters["case"]["name"]))
    cases.discard(UNMATCHED_TESTCASES)
    return cases


def _require_collected_testcases(config, items) -> None:
    """A testcase-only selection naming no case of this family fails unless another family of
    the session owns one of the testcases; then this family has nothing to run and skips."""
    _, testcase_filters = _filters(config)
    if not testcase_filters & _collected_cases(items):
        pytest.fail(f"--e2e-testcase {', '.join(sorted(testcase_filters))} matches no E2E case "
                    f"collected in this session; {FAMILY}'s testcases are "
                    f"{', '.join(sorted(CASES))}")
    pytest.skip(f"no {FAMILY} testcase is selected")


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters, testcase_filters = _filters(config)
    if not model_filters and not testcase_filters:
        return sorted(CASES), False
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (not model_filters or FAMILY in model_filters or name in model_filters
                       or manifest["name"] in model_filters)
        if model_match and (not testcase_filters or name in testcase_filters):
            selected.append(name)
    if not selected and model_filters & OWN_NAMES:
        # Pytest would skip the empty parametrization, and the run would pass without a test.
        raise pytest.UsageError(
            f"no {FAMILY} testcase matches the explicit selection (--e2e-testcase "
            f"{', '.join(sorted(testcase_filters))}); its testcases are {', '.join(sorted(CASES))}")
    if not selected and not model_filters:
        # The same for a testcase-only selection, unless another family owns the testcases;
        # test_e2e decides once the session is collected.
        return [UNMATCHED_TESTCASES], True
    return sorted(selected), True


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        names, enabled = _selected_cases(metafunc.config)
        parameters = names
        if not enabled:
            parameters = [
                pytest.param(name, marks=pytest.mark.skip(
                    reason="direct E2E requires one of the three explicit E2E selectors"))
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
        snapshot = snapshot_download(repo_id=manifest["hf_id"], revision=manifest["hf_revision"],
                                     local_files_only=True)
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot)


def _runtime() -> tuple[Path, Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    native_build = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"),
                                  "TRTMC_NATIVE_BUILD_DIR")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    return binary, runtime_root, native_build


def _thresholds(case_name: str) -> dict:
    path = TEST_ROOT / "thresholds" / f"{case_name}.json"
    assert path.is_file(), f"selected {FAMILY} E2E requires exact thresholds: {path}"
    return json.loads(path.read_text(encoding="utf-8"))["threshold_overrides"]


def _environment(runtime_root: Path) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value)
    return env


def _build(model_dir: Path, bundle: Path, manifest: dict) -> None:
    build(BuildRequest(
        model_dir=model_dir, output_path=bundle, family=FAMILY, task=manifest["task"],
        precision=manifest["precision"], quantization=manifest.get("quantization"),
        image_height=manifest["image_height"],
        image_width=manifest["image_width"], video_num_frames=manifest["video_num_frames"],
        tensor_parallel_size=manifest["tensor_parallel_size"]))


def _initial_image(manifest: dict, case: dict, tmp_path: Path) -> tuple[Path, np.ndarray]:
    """The case's photograph center-cropped to the video aspect and resized to its size."""
    from PIL import Image

    height, width = int(manifest["image_height"]), int(manifest["image_width"])
    source = Image.open(TEST_ROOT / case["image"]).convert("RGB")
    crop_width = min(source.width, round(source.height * width / height))
    crop_height = min(source.height, round(crop_width * height / width))
    left = (source.width - crop_width) // 2
    top = (source.height - crop_height) // 2
    image = source.crop((left, top, left + crop_width, top + crop_height))
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    path = tmp_path / "initial.png"
    image.save(path)
    return path, np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _config_arguments(case: dict) -> list[str]:
    arguments = ["--seed", str(case["seed"]), "--num-steps", str(case["num_steps"])]
    for name in CONFIG_OVERRIDES:
        if name in case:
            arguments += ["--set", f"{name}={case[name]}"]
    return arguments


def _native(binary: Path, runtime_root: Path, bundle: Path, image: Path, case: dict,
            directory: Path) -> tuple[np.ndarray, dict]:
    from PIL import Image

    completed = subprocess.run(
        [str(binary), "generate-video", str(bundle), "--runtime-root", str(runtime_root),
         "--image", str(image), "--prompt", "", "--output", str(directory),
         *_config_arguments(case)],
        check=True, capture_output=True, text=True, env=_environment(runtime_root), timeout=3600)
    payloads = [line for line in completed.stdout.splitlines() if line.startswith("{")]
    assert len(payloads) == 1, f"generate-video printed no single result: {completed.stdout[-500:]}"
    payload = json.loads(payloads[0])
    frames = np.stack([np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
                       for path in payload["frames"]])
    return frames, payload


def _sdk_frames(native_build: Path, runtime_root: Path, bundle: Path, pixels: np.ndarray,
                case: dict, tmp_path: Path) -> dict[str, np.ndarray]:
    """Run the public C (uint8 input) and C++ (float32 input) consumers with the case's seed."""
    raw = tmp_path / "sdk-input.rgb.u8"
    np.ascontiguousarray(pixels).tofile(raw)
    height, width = pixels.shape[:2]
    frames = {}
    for language in SDK_LANGUAGES:
        consumer = native_build / f"test_{FAMILY}_sdk_{language}"
        assert consumer.is_file(), f"build the family-owned SDK consumer: {consumer.name}"
        output = tmp_path / f"sdk-{language}.f32"
        completed = subprocess.run(
            [str(consumer), str(bundle), str(runtime_root), str(raw), str(height), str(width),
             str(case["seed"]), str(case["num_steps"]), str(output)],
            check=True, capture_output=True, text=True, env=_environment(runtime_root),
            timeout=3600)
        payloads = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        assert len(payloads) == 1, f"the {language} consumer must print one result"
        payload = json.loads(payloads[0])
        assert payload["task"] == "initial_image_text_to_video"
        values = np.fromfile(output, dtype=np.float32)
        frames[language] = values.reshape(payload["frames"], height, width, 3)
    return frames


def _official(model_dir: Path, manifest: dict, case: dict, image: Path,
              precision: str) -> np.ndarray:
    import torch
    from diffusers import StableVideoDiffusionPipeline
    from PIL import Image

    # The reference runs without TF32; the caller's settings come back, also on failure.
    matmul, cudnn = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        dtype = torch.float32 if precision == "fp32" else torch.float16
        pipeline = StableVideoDiffusionPipeline.from_pretrained(str(model_dir), torch_dtype=dtype)
        pipeline.to("cuda")
        pipeline.set_progress_bar_config(disable=True)
        height, width = int(manifest["image_height"]), int(manifest["image_width"])
        frames = int(manifest["video_num_frames"])
        overrides = {name: case[name] for name in CONFIG_OVERRIDES if name in case}
        # The pipeline's first draw is the float32 conditioning-image noise and its second
        # the latents, in the pipeline dtype. Both precisions are given the float32 second
        # draw the native runtime makes, cast to the pipeline dtype, so their starting
        # point is the same by construction.
        generator = torch.Generator("cpu").manual_seed(int(case["seed"]))
        torch.randn((1, 3, height, width), generator=generator)
        factor = pipeline.vae_scale_factor
        latents = torch.randn((1, frames, pipeline.unet.config.in_channels // 2, height // factor,
                               width // factor), generator=generator)
        with torch.no_grad():
            output = pipeline(
                Image.open(image).convert("RGB"), height=height, width=width, num_frames=frames,
                num_inference_steps=int(case["num_steps"]), decode_chunk_size=frames,
                generator=torch.Generator("cpu").manual_seed(int(case["seed"])),
                latents=latents.to(dtype), output_type="np", **overrides).frames[0]
        del pipeline
        torch.cuda.empty_cache()
    finally:
        torch.set_float32_matmul_precision(matmul)
        torch.backends.cudnn.allow_tf32 = cudnn
    return np.asarray(output, dtype=np.float32)


def _quantize(frames: np.ndarray) -> np.ndarray:
    """The CLI's PNG rounding: clamp to [0, 1], scale by 255 in float32, add 0.5, truncate."""
    # Clamping would turn an infinity into a valid pixel, and the cast a NaN into one.
    assert np.isfinite(frames).all(), "frames must be finite before quantization"
    values = np.clip(frames.astype(np.float32), np.float32(0.0), np.float32(1.0))
    return (values * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)


def _psnr(left: np.ndarray, right: np.ndarray) -> float:
    # Broadcasting would compare images of different shapes.
    assert left.shape == right.shape, f"image shapes differ: {left.shape} vs {right.shape}"
    mse = float(np.mean((left.astype(np.float64) - right.astype(np.float64)) ** 2))
    return 99.0 if mse == 0.0 else 10.0 * float(np.log10(255.0 ** 2 / mse))


def _frame_psnrs(native: np.ndarray, reference: np.ndarray) -> list[float]:
    # zip would stop at the shorter clip and compare only its frames.
    assert native.shape == reference.shape, (
        f"clip shapes differ: {native.shape} vs {reference.shape}")
    return [_psnr(left, right) for left, right in zip(native, reference)]


def _windowed_ssim(left: np.ndarray, right: np.ndarray, window: int = SSIM_WINDOW) -> float:
    """Mean per-channel RGB SSIM over non-overlapping ``window`` x ``window`` tiles."""
    assert left.shape == right.shape, f"image shapes differ: {left.shape} vs {right.shape}"
    assert left.ndim == 3 and left.shape[2] == 3, f"expected [H, W, 3] RGB images, got {left.shape}"
    assert not isinstance(window, bool) and isinstance(window, int) and window >= 1, (
        f"invalid SSIM window: {window!r}")
    assert left.shape[0] >= window and left.shape[1] >= window, (
        f"image {left.shape[:2]} is smaller than {window}x{window} SSIM window")
    assert left.shape[0] % window == 0 and left.shape[1] % window == 0, (
        f"image {left.shape[:2]} must be divisible by {window}x{window} SSIM window")
    assert np.isfinite(left).all() and np.isfinite(right).all(), "images must be finite"

    def tiles(image: np.ndarray) -> np.ndarray:
        values = image.astype(np.float64) / 255.0
        height, width, channels = values.shape
        return (
            values.reshape(height // window, window, width // window, window, channels)
            .transpose(0, 2, 4, 1, 3)
            .reshape(-1, window * window)
        )

    left_tiles, right_tiles = tiles(left), tiles(right)
    mean_left, mean_right = left_tiles.mean(axis=1), right_tiles.mean(axis=1)
    covariance = (
        (left_tiles - mean_left[:, None]) * (right_tiles - mean_right[:, None])
    ).mean(axis=1)
    luminance_term = (2.0 * mean_left * mean_right + 0.01 ** 2) / (
        mean_left ** 2 + mean_right ** 2 + 0.01 ** 2
    )
    structure_term = (2.0 * covariance + 0.03 ** 2) / (
        left_tiles.var(axis=1) + right_tiles.var(axis=1) + 0.03 ** 2
    )
    return float((luminance_term * structure_term).mean())


def _frame_ssims(native: np.ndarray, reference: np.ndarray,
                 window: int = SSIM_WINDOW) -> list[float]:
    assert native.shape == reference.shape, (
        f"clip shapes differ: {native.shape} vs {reference.shape}")
    assert native.ndim == 4 and native.shape[0] > 0, (
        f"expected non-empty [T, H, W, 3] clip, got {native.shape}")
    return [_windowed_ssim(left, right, window) for left, right in zip(native, reference)]


def _finite_threshold(value, label: str) -> float:
    assert (isinstance(value, (int, float)) and not isinstance(value, bool)
            and np.isfinite(float(value))), f"invalid {label}: {value!r}"
    return float(value)


def _evaluate_fp16_shortfall(
    native_psnrs: list[float], official_psnrs: list[float], thresholds: dict
) -> tuple[dict, dict | None, float | None]:
    """Evaluate mean PSNR shortfall against the official FP16 pipeline.

    Returns ``(observation, enforced_check_or_none, limit_or_none)``. When the case
    thresholds omit ``max_mean_psnr_shortfall_vs_official_fp16_db``, the shortfall is
    recorded as informational evidence only (``enforced: False``).
    """
    assert native_psnrs and official_psnrs, "PSNR lists must be non-empty"
    native_mean = float(np.mean(native_psnrs))
    official_min = float(min(official_psnrs))
    official_mean = float(np.mean(official_psnrs))
    shortfall = official_mean - native_mean
    has_limit = "max_mean_psnr_shortfall_vs_official_fp16_db" in thresholds
    observation = {
        "scope": "independent_reference",
        "enforced": has_limit,
        "official_fp16_min_frame_psnr_vs_fp32_db": official_min,
        "official_fp16_mean_frame_psnr_vs_fp32_db": official_mean,
        "native_mean_frame_psnr_vs_fp32_db": native_mean,
        "mean_psnr_shortfall_vs_official_fp16_db": shortfall,
    }
    if not has_limit:
        return observation, None, None
    limit = _finite_threshold(
        thresholds["max_mean_psnr_shortfall_vs_official_fp16_db"], "FP16 shortfall threshold")
    observation["max_mean_psnr_shortfall_vs_official_fp16_db"] = limit
    check = _check_row(
        "mean_psnr_shortfall_vs_official_fp16",
        "Mean PSNR shortfall vs the official FP16 pipeline (dB)",
        "independent_reference",
        shortfall,
        "<=",
        limit,
    )
    return observation, check, limit


def _evaluate_reference_checks(
    case_name: str, precision: str, native: np.ndarray, references: dict[str, np.ndarray],
    thresholds: dict
) -> tuple[list[dict], dict | None]:
    """Compare native frames against official FP32 (and optionally official FP16)."""
    exact = references["fp32"]
    native_psnrs = _frame_psnrs(native, exact)
    print(f"{FAMILY} {case_name} native {precision} vs official fp32: "
          f"min {min(native_psnrs):.2f} mean {np.mean(native_psnrs):.2f} dB")
    ref_checks = [
        _check_row("min_frame_psnr_vs_official_fp32",
                   "Native vs official FP32: min frame PSNR (dB)", "independent_reference",
                   min(native_psnrs), ">=",
                   _finite_threshold(thresholds["min_frame_psnr_vs_official_fp32"],
                                     "min FP32 PSNR threshold")),
        _check_row("mean_frame_psnr_vs_official_fp32",
                   "Native vs official FP32: mean frame PSNR (dB)", "independent_reference",
                   np.mean(native_psnrs), ">=",
                   _finite_threshold(thresholds["min_mean_psnr_vs_official_fp32"],
                                     "mean FP32 PSNR threshold")),
    ]
    has_min_ssim = "min_frame_ssim_vs_official_fp32" in thresholds
    has_mean_ssim = "min_mean_ssim_vs_official_fp32" in thresholds
    if has_min_ssim or has_mean_ssim:
        # 8x8 per-channel RGB windowed SSIM against official FP32. For svd-xt-fp16
        # (576 x 1024 x 25), healthy GB300 builds measure min 0.9296-0.9318 / mean
        # 0.9803-0.9806 (official FP16: 0.9902 / 0.9932), whereas degraded clips fall below
        # both bounds (4x box blur: min 0.8482 / mean 0.8526, additive noise std=8: min
        # 0.6433 / mean 0.6476, 1-frame shift: min 0.7072 / mean 0.7412).
        native_ssims = _frame_ssims(native, exact)
        min_ssim, mean_ssim = float(min(native_ssims)), float(np.mean(native_ssims))
        print(f"{FAMILY} {case_name} native {precision} vs official fp32 windowed SSIM: "
              f"min {min_ssim:.4f} mean {mean_ssim:.4f}")
        if has_min_ssim:
            ref_checks.append(_check_row(
                "min_frame_ssim_vs_official_fp32",
                "Native vs official FP32: min frame windowed SSIM", "independent_reference",
                min_ssim, ">=",
                _finite_threshold(thresholds["min_frame_ssim_vs_official_fp32"],
                                  "min FP32 SSIM threshold")))
        if has_mean_ssim:
            ref_checks.append(_check_row(
                "mean_frame_ssim_vs_official_fp32",
                "Native vs official FP32: mean windowed SSIM", "independent_reference",
                mean_ssim, ">=",
                _finite_threshold(thresholds["min_mean_ssim_vs_official_fp32"],
                                  "mean FP32 SSIM threshold")))
    fp16_observation = None
    if "fp16" in references:
        official_psnrs = _frame_psnrs(references["fp16"], exact)
        print(f"{FAMILY} {case_name} official fp16 vs official fp32: "
              f"min {min(official_psnrs):.2f} mean {np.mean(official_psnrs):.2f} dB")
        # TensorRT tactic selection variance over 25 denoising steps moves full-size
        # svd-xt-fp16 shortfalls across a range (1.04 to 4.85 dB on GB300) that overlaps
        # FP16-accumulating builds (3.52 to 4.12 dB on GB300), so full-size shortfall is
        # recorded as informational evidence while tests/test_graphs.py and
        # tests/test_checkpoint_components.py deterministically guard FP32 accumulation.
        # svd-xt-fp16-l0 retains its 2.2 dB bound: healthy -0.17 to 1.71 dB over nine B300
        # runs and -1.04 to 0.32 dB over four GB300 builds; FP16-accumulating 2.72 to 3.23 dB
        # over four B300 runs.
        fp16_observation, shortfall_check, limit = _evaluate_fp16_shortfall(
            native_psnrs, official_psnrs, thresholds)
        shortfall = fp16_observation["mean_psnr_shortfall_vs_official_fp16_db"]
        mode = f"bound <= {limit:.2f} dB" if limit is not None else "informational"
        print(f"{FAMILY} {case_name} mean PSNR shortfall vs official fp16: "
              f"{shortfall:.2f} dB ({mode})")
        if shortfall_check is not None:
            ref_checks.append(shortfall_check)
    return ref_checks, fp16_observation


def _check_row(name: str, label: str, scope: str, actual: float, operator: str,
               expected: float) -> dict:
    """One evidence-report row: the measured value, its limit and the verdict."""
    actual, expected = float(actual), float(expected)
    passed = actual >= expected if operator == ">=" else actual <= expected
    return {"name": name, "label": label, "scope": scope, "actual": actual,
            "operator": operator, "expected": expected, "passed": passed}


def _animation(frames: np.ndarray, fps: int, path: Path) -> Path | None:
    """The frames as a looping GIF for the evidence report (written only when recording)."""
    if not evidence_enabled():
        return None
    from PIL import Image

    try:
        first, *rest = (Image.fromarray(frame) for frame in frames)
        first.save(path, save_all=True, append_images=rest, duration=round(1000 / fps), loop=0)
    except (OSError, ValueError) as error:
        record_evidence("attachment_error", {"attachment": path.name, "error": str(error)})
        return None
    return path


def _record_reference(references: dict[str, np.ndarray], fps: int, tmp_path: Path,
                      native_video: Path | None, precision: str, checks: list[dict],
                      *, fp16_enforced: bool = False) -> None:
    """The official clips next to the native one, and every check of the case with its limit."""
    if not evidence_enabled():
        return
    videos = {name: _animation(frames, fps, tmp_path / f"official-{name}.gif")
              for name, frames in references.items()}
    record_evidence("reference", {
        "source": "official diffusers StableVideoDiffusionPipeline, TF32 off, same seed and "
                  "initial latents as the native run",
        "precisions": sorted(references)})
    views = [{"title": "Sample 0 / reference", "video": videos["fp32"],
              "caption": "Official pipeline, FP32"}]
    if "fp16" in videos:
        caption = (
            "The precision reference of the FP16 shortfall check"
            if fp16_enforced
            else "Official pipeline, FP16 (informational comparison)"
        )
        views.append({"title": "Official FP16 pipeline", "video": videos["fp16"],
                      "caption": caption})
    record_evidence("views", views)
    record_evidence("reference_comparison", {
        "label": f"Native {precision.upper()} frames vs the official FP32 pipeline",
        "scope": "independent_reference", "enforced": True,
        "native": native_video, "reference": videos["fp32"], "checks": checks})


def test_e2e(case_name: str, tmp_path: Path, request) -> None:
    if case_name == UNMATCHED_TESTCASES:
        _require_collected_testcases(request.config, request.session.items)
    _, manifest, case = CASES[case_name]
    assert manifest["trust_remote_code"] is False
    thresholds = _thresholds(case_name)
    binary, runtime_root, native_build = _runtime()
    model_dir = _model_dir(manifest)
    bundle = tmp_path / manifest["bundle"]
    image, pixels = _initial_image(manifest, case, tmp_path)
    frames = int(manifest["video_num_frames"])
    shape = (frames, int(manifest["image_height"]), int(manifest["image_width"]), 3)
    fps = int(case.get("fps", DEFAULT_FPS))
    precision = str(manifest["precision"])
    record_evidence("inputs", {
        "manifest": manifest, "case": case, "image": image, "prompt": "",
        "seed": int(case["seed"]), "num_steps": int(case["num_steps"]), "num_frames": frames,
        "fps": fps, "height": shape[1], "width": shape[2]})
    record_evidence("thresholds", thresholds)

    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
    with evidence_stage("native"):
        native, payload = _native(binary, runtime_root, bundle, image, case, tmp_path / "native")
    print(f"{FAMILY} {case_name}: native generation {payload['inference_ms']:.0f} ms")
    native_video = _animation(native, fps, tmp_path / f"native-{precision}.gif")
    record_evidence("native", {"shape": list(native.shape), "inference_ms": payload["inference_ms"],
                               "timestamps_seconds": payload["timestamps_seconds"]})
    record_evidence("views", [{"title": "Sample 0 / native", "video": native_video,
                               "caption": f"Native {precision.upper()} bundle, {frames} frames "
                                          f"at {fps} fps"}])
    assert native.shape == shape
    assert payload["conditioned_prefix_frames"] == 0, "every frame is generated"
    assert payload["timestamps_seconds"] == pytest.approx([index / fps for index in range(frames)])

    # The public C and C++ SDKs run the same Task on the same pixels. The consumers pass
    # only the seed and the step count, so the comparison needs a case that leaves every
    # other Config field at its default.
    checks = []
    sdk_unpassed = [name for name in CONFIG_OVERRIDES if name in case]
    if sdk_unpassed:
        print(f"{FAMILY} {case_name}: SDK parity not compared, the consumers do not pass "
              + ", ".join(sdk_unpassed))
    else:
        with evidence_stage("sdk"):
            sdk = _sdk_frames(native_build, runtime_root, bundle, pixels, case, tmp_path)
        for language, values in sdk.items():
            assert values.shape == shape
            sdk_psnr = min(_frame_psnrs(_quantize(values), native))
            print(f"{FAMILY} {case_name} {language} SDK vs CLI: min frame PSNR {sdk_psnr:.2f} dB")
            checks.append(_check_row(
                f"{language}_sdk_min_frame_psnr",
                f"{SDK_LANGUAGES[language]} SDK vs CLI: min frame PSNR (dB)", "contract",
                sdk_psnr, ">=", thresholds["min_sdk_frame_psnr"]))
            assert sdk_psnr >= float(thresholds["min_sdk_frame_psnr"])

    # Task invariants: the clip starts at the conditioning image and moves.
    first_psnr = _psnr(native[0], pixels)
    motion = float(np.mean(np.abs(native[-1].astype(np.float64) - native[0].astype(np.float64))))
    print(f"{FAMILY} {case_name}: first frame vs image {first_psnr:.2f} dB, "
          f"mean |last - first| {motion:.2f} / 255")
    checks += [
        _check_row("first_frame_psnr_vs_image", "First frame vs the initial image: PSNR (dB)",
                   "contract", first_psnr, ">=", thresholds["min_first_frame_psnr_vs_image"]),
        _check_row("mean_abs_motion", "Mean |last frame - first frame| (of 255)", "contract",
                   motion, ">=", thresholds["min_mean_abs_motion"]),
    ]
    assert first_psnr >= float(thresholds["min_first_frame_psnr_vs_image"])
    assert motion >= float(thresholds["min_mean_abs_motion"])

    with evidence_stage("reference"):
        references = {name: _quantize(_official(model_dir, manifest, case, image, name))
                      for name in case["reference_precisions"]}
    ref_checks, fp16_observation = _evaluate_reference_checks(
        case_name, precision, native, references, thresholds)
    checks += ref_checks
    if fp16_observation is not None:
        record_evidence("official_fp16_observation", fp16_observation)
    _record_reference(
        references, fps, tmp_path, native_video, precision, checks,
        fp16_enforced=bool(fp16_observation and fp16_observation["enforced"]))
    for check in ref_checks:
        assert check["passed"], (
            f"{check['name']}: {check['actual']} {check['operator']} {check['expected']}")
