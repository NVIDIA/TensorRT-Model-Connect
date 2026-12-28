# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end validation of Kandinsky ImageSR 2.0 against the upstream Diffusers pipeline."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from families.kandinsky_imagesr.checkpoint import parse_pipeline_config
from tools.e2e_evidence import evidence_stage, mark_loaded, record_evidence

TEST_ROOT = Path(__file__).resolve().parent
REPO_ROOT = TEST_ROOT.parents[2]
FAMILY = "kandinsky_imagesr"
ELSEWHERE = "kandinsky-imagesr-other-family"

_BUILD_ENV_KEYS = (
    "PATH",
    "USER",
    "LOGNAME",
    "LD_LIBRARY_PATH",
    "CUDA_VISIBLE_DEVICES",
    "LIBNVVM_DISABLE_CONCURRENT_API",
    "PYTHONNOUSERSITE",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
)
_REFERENCE_ENV_KEYS = (
    "PATH",
    "USER",
    "LOGNAME",
    "TMPDIR",
    "TEMP",
    "TMP",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_MODULES_CACHE",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "CUDA_VISIBLE_DEVICES",
    "LD_LIBRARY_PATH",
    "PYTHONNOUSERSITE",
)
_NATIVE_ENV_KEYS = (
    "PATH",
    "LD_LIBRARY_PATH",
    "CUDA_VISIBLE_DEVICES",
    "TMPDIR",
    "TEMP",
    "TMP",
    "TRTMC_RUNTIME_ROOT",
    "TRTMC_NATIVE_BUILD_DIR",
    "TRTMC_BINARY",
)
_EXPECTED_REFERENCE_FILES = frozenset(
    {
        "__init__.py",
        "attention.py",
        "baked_transformer.py",
        "image_processor.py",
        "pipeline.py",
        "png.py",
        "quantization.py",
        "tiling.py",
    }
)

# Parity thresholds for native BF16/FP32 TensorRT vs the isolated upstream Diffusers BF16 reference
# on 8-bit RGB outputs (single-tile x4 and multi-tile x2 with Hanning overlap blending).
MIN_PSNR_DB = 28.0
MAX_MEAN_ABS_RGB_ERROR = 6.0
MAX_SEAM_BAND_ABS_RGB_ERROR = 6.0
MIN_COSINE_SIMILARITY = 0.995
MAX_CLI_SDK_ABS_DIFF = 1.0
TILE_SIZE_HR = 1024


def _manifests():
    for path in sorted((TEST_ROOT / "manifests").glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        for case in manifest["testcases"]:
            yield manifest, case


def _case_index():
    cases = {}
    for manifest, case in _manifests():
        name = case["name"]
        assert name not in cases, f"duplicate Kandinsky ImageSR E2E case {name}"
        cases[name] = (manifest, case)
    return cases


CASES = _case_index()


def _filters(config, option):
    return {
        item.strip()
        for value in config.getoption(option) or []
        for item in str(value).split(",")
        if item.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _filters(config, "--e2e-model")
    testcases = _filters(config, "--e2e-testcase")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    manifest_names = {manifest["name"] for manifest, _ in CASES.values()}
    family_tokens = {FAMILY} | manifest_names | set(CASES)
    unknown = {
        name
        for name in models
        if name.startswith((f"{FAMILY}-", "kandinsky-imagesr-")) and name not in family_tokens
    } | {
        name
        for name in testcases
        if name.startswith((f"{FAMILY}-", "kandinsky-imagesr-")) and name not in CASES
    }
    if unknown:
        raise pytest.UsageError(f"unknown Kandinsky ImageSR E2E case: {', '.join(sorted(unknown))}")
    if not models and not testcases:
        params = [
            pytest.param(name, id=name, marks=[pytest.mark.skip(reason="select an E2E case")])
            for name in CASES
        ]
    elif models and not models.intersection(family_tokens):
        params = []
    else:
        params = [
            pytest.param(name, id=name)
            for name, (manifest, _) in CASES.items()
            if (not models or models.intersection({FAMILY, manifest["name"], name}))
            and (not testcases or name in testcases)
        ]
        if not params:
            if models.intersection(family_tokens):
                raise pytest.UsageError(
                    "the explicit Kandinsky ImageSR E2E selectors do not select a case"
                )
            params = [pytest.param(ELSEWHERE, id=ELSEWHERE)]
    metafunc.parametrize("case_name", params)


def _require_known_case(case_name: str, request: pytest.FixtureRequest) -> None:
    requested = _filters(request.config, "--e2e-testcase")
    if requested:
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec") and re.fullmatch(r"test_.*e2e", item.originalname or "")
        } - {ELSEWHERE}
        missing = requested - collected
        if missing:
            pytest.fail(f"E2E selectors matched no collected cases: {sorted(missing)}")
    if case_name == ELSEWHERE:
        pytest.skip("The selection belongs to another collected family")


def _filtered_env(keys: tuple[str, ...]) -> dict[str, str]:
    return {k: v for k in keys if (v := os.environ.get(k)) is not None}


def _run_checked(
    cmd: list[str],
    *,
    label: str,
    env: dict[str, str],
    pass_fds: tuple[int, ...] = (),
    timeout: int = 600,
) -> None:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        pass_fds=pass_fds,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{label} failed with exit code {proc.returncode}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )


def _prepare_lowres_input(source_path: Path, dst_path: Path, width: int, height: int) -> Path:
    with Image.open(source_path) as opened:
        resized = opened.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
        resized.save(dst_path)
    return dst_path


def _reference_source_dir() -> Path:
    value = os.environ.get("TRTMC_REFERENCE_SOURCE_DIR")
    assert value, (
        "selected kandinsky_imagesr E2E requires TRTMC_REFERENCE_SOURCE_DIR pointing to "
        "the pinned checkout declared in families/kandinsky_imagesr/tests/reference-source.json"
    )
    source = Path(value).resolve()
    src_root = source / "src"
    assert src_root.is_dir() and not src_root.is_symlink(), src_root
    pkg_dir = src_root / "kandinsky_image_sr"
    assert pkg_dir.is_dir() and not pkg_dir.is_symlink(), pkg_dir
    for name in sorted(_EXPECTED_REFERENCE_FILES):
        entry = pkg_dir / name
        assert entry.is_file() and not entry.is_symlink(), entry
    return source


def _isolated_cache_env(base_env: dict[str, str], tmp_path: Path) -> dict[str, str]:
    cache_root = tmp_path / "cache"
    for sub in ("home", "xdg", "torch", "inductor", "triton", "cuda", "tmp"):
        (cache_root / sub).mkdir(parents=True, exist_ok=True)
    env = dict(base_env)
    env["HOME"] = str(cache_root / "home")
    env["XDG_CACHE_HOME"] = str(cache_root / "xdg")
    env["TORCH_HOME"] = str(cache_root / "torch")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor")
    env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
    env["CUDA_CACHE_PATH"] = str(cache_root / "cuda")
    tmp_dir = str(cache_root / "tmp")
    env["TMPDIR"] = tmp_dir
    env["TEMP"] = tmp_dir
    env["TMP"] = tmp_dir
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_reference(
    reference_source: Path,
    snapshot: Path,
    lowres_path: Path,
    output_path: Path,
    tmp_path: Path,
    *,
    upscale_factor: int,
    creativity: int,
    overlap: float,
) -> None:
    ref_env = _isolated_cache_env(_filtered_env(_REFERENCE_ENV_KEYS), tmp_path)
    ref_env["HF_HUB_OFFLINE"] = "1"
    ref_env["TRANSFORMERS_OFFLINE"] = "1"
    with output_path.open("wb") as out_fh:
        fd = out_fh.fileno()
        _run_checked(
            [
                sys.executable,
                "-I",
                "-B",
                str(TEST_ROOT / "reference.py"),
                "--reference-source",
                str(reference_source),
                "--checkpoint",
                str(snapshot),
                "--input",
                str(lowres_path),
                "--output-fd",
                str(fd),
                "--upscale-factor",
                str(upscale_factor),
                "--creativity",
                str(creativity),
                "--overlap",
                str(overlap),
            ],
            label="reference pipeline",
            env=ref_env,
            pass_fds=(fd,),
        )


def _sdk_binary() -> Path:
    candidates = []
    for env_key in ("TRTMC_NATIVE_BUILD_DIR", "TRTMC_RUNTIME_ROOT"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val) / "test_kandinsky_imagesr_sdk_cpp")
            candidates.append(
                Path(val) / "families/kandinsky_imagesr/runtime/test_kandinsky_imagesr_sdk_cpp"
            )
    trtmc_bin = os.environ.get("TRTMC_BINARY")
    if trtmc_bin:
        candidates.append(Path(trtmc_bin).resolve().parent / "test_kandinsky_imagesr_sdk_cpp")
    for path in candidates:
        if path.is_file():
            return path
    raise AssertionError(
        "missing C++ SDK consumer binary test_kandinsky_imagesr_sdk_cpp; searched: "
        + ", ".join(str(p) for p in candidates)
    )


def _run_sdk_consumer(
    bundle: Path,
    lowres_path: Path,
    tmp_path: Path,
    *,
    width: int,
    height: int,
    upscale_factor: int,
    creativity: int,
    overlap: float,
) -> np.ndarray:
    sdk_bin = _sdk_binary()

    with Image.open(lowres_path) as img:
        raw_u8 = np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))
    raw_in = tmp_path / "lowres.rgb"
    raw_in.write_bytes(raw_u8.tobytes())

    native_env = _isolated_cache_env(_filtered_env(_NATIVE_ENV_KEYS), tmp_path)
    out_raw = tmp_path / "sdk_output.f32"
    with out_raw.open("wb") as fh:
        fd = fh.fileno()
        _run_checked(
            [
                str(sdk_bin),
                str(bundle),
                os.environ["TRTMC_RUNTIME_ROOT"],
                str(raw_in),
                str(height),
                str(width),
                str(upscale_factor),
                str(creativity),
                str(overlap),
                str(fd),
            ],
            label="C++ SDK consumer",
            env=native_env,
            pass_fds=(fd,),
        )
    out_h = height * upscale_factor
    out_w = width * upscale_factor
    arr = np.frombuffer(out_raw.read_bytes(), dtype=np.float32).reshape(out_h, out_w, 3).copy()
    assert np.isfinite(arr).all()
    assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0
    return arr


def _rgb_samples(path: Path, width: int, height: int) -> np.ndarray:
    with Image.open(path) as img:
        assert img.mode == "RGB"
        assert img.size == (width, height)
        return np.asarray(img, dtype=np.float64)


def _validate_snapshot_dir(snapshot: Path) -> None:
    if not snapshot.is_dir():
        raise FileNotFoundError(f"Checkpoint snapshot directory does not exist: {snapshot}")
    parse_pipeline_config(snapshot)


@pytest.fixture(scope="module")
def built_bundles(tmp_path_factory):
    from huggingface_hub import snapshot_download

    cache: dict[str, tuple[Path, Path, bool]] = {}

    def get(manifest: dict) -> tuple[Path, Path, bool]:
        name = manifest["name"]
        if name not in cache:
            explicit = os.environ.get("TRTMC_KANDINSKY_IMAGESR_MODEL_DIR")
            local_override = bool(explicit)
            if explicit:
                snapshot = Path(explicit)
                _validate_snapshot_dir(snapshot)
            else:
                snapshot = Path(
                    snapshot_download(
                        repo_id=manifest["hf_id"],
                        revision=manifest["hf_revision"],
                        local_files_only=True,
                    )
                )
                _validate_snapshot_dir(snapshot)
            build_dir = tmp_path_factory.mktemp(name)
            bundle = build_dir / manifest["bundle"]
            build_env = _isolated_cache_env(_filtered_env(_BUILD_ENV_KEYS), build_dir)
            build_env["PYTHONPATH"] = os.pathsep.join(
                (str(REPO_ROOT / "core" / "builder"), str(REPO_ROOT))
            )
            build_env["HF_HUB_OFFLINE"] = "1"
            build_env["TRANSFORMERS_OFFLINE"] = "1"
            with evidence_stage("build"):
                _run_checked(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "tensorrt_model_connect",
                        "build",
                        str(snapshot),
                        "-o",
                        str(bundle),
                        "--family",
                        FAMILY,
                        "--task",
                        str(manifest["task"]),
                        "--precision",
                        str(manifest["precision"]),
                        "--tensor-parallel-size",
                        str(manifest["tensor_parallel_size"]),
                        "--quantization",
                        str(manifest.get("quantization", "none")),
                    ],
                    label="bundle build",
                    env=build_env,
                    timeout=1800,
                )
            cache[name] = (snapshot, bundle, local_override)
        return cache[name]

    return get


def _tile_seam_max_mae(
    delta: np.ndarray, *, out_h: int, out_w: int, factor: int, overlap: float
) -> float | None:
    lq_tile = TILE_SIZE_HR // factor
    stride = max(1, int(lq_tile * (1.0 - overlap)))
    seam_maes: list[float] = []
    for axis, length in ((0, out_h), (1, out_w)):
        lq_len = max(length // factor, lq_tile)
        if lq_len <= lq_tile:
            continue
        positions = list(range(0, lq_len - lq_tile, stride))
        if not positions or positions[-1] + lq_tile < lq_len:
            positions.append(lq_len - lq_tile)
        for idx in range(len(positions) - 1):
            boundaries = (positions[idx + 1] * factor, (positions[idx] + lq_tile) * factor)
            for pos in boundaries:
                lo = max(0, pos - 8)
                hi = min(length, pos + 8)
                if hi <= lo:
                    continue
                band = delta[lo:hi, :, :] if axis == 0 else delta[:, lo:hi, :]
                seam_maes.append(float(np.mean(np.abs(band))))
    return max(seam_maes) if seam_maes else None


@pytest.mark.trt
def test_e2e(case_name, request, built_bundles, tmp_path):
    _require_known_case(case_name, request)
    manifest, case = CASES[case_name]
    reference_source = _reference_source_dir()
    snapshot, bundle, local_override = built_bundles(manifest)

    in_w = int(case["input_width"])
    in_h = int(case["input_height"])
    factor = int(case["upscale_factor"])
    creativity = int(case["creativity"])
    overlap = float(case["overlap"])
    use_cli = bool(case.get("use_cli", False))
    out_w = in_w * factor
    out_h = in_h * factor

    lowres_input = _prepare_lowres_input(
        TEST_ROOT / case["test_image"],
        tmp_path / "lowres_input.png",
        in_w,
        in_h,
    )
    record_evidence(
        "inputs",
        {
            "image": lowres_input,
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
            "local_override": local_override,
            "input_size": [in_w, in_h],
            "upscale_factor": factor,
            "creativity": creativity,
            "overlap": overlap,
        },
    )

    native_png = tmp_path / "native.png"
    with evidence_stage("native"):
        sdk_f32 = _run_sdk_consumer(
            bundle,
            lowres_input,
            tmp_path,
            width=in_w,
            height=in_h,
            upscale_factor=factor,
            creativity=creativity,
            overlap=overlap,
        )
        sdk_u8 = np.rint(sdk_f32 * 255.0).astype(np.uint8)
        if use_cli:
            cli_env = _isolated_cache_env(_filtered_env(_NATIVE_ENV_KEYS), tmp_path)
            _run_checked(
                [
                    os.environ["TRTMC_BINARY"],
                    "generate-image",
                    str(bundle),
                    "--runtime-root",
                    os.environ["TRTMC_RUNTIME_ROOT"],
                    "--task",
                    manifest["task"],
                    "--image",
                    str(lowres_input),
                    "--prompt",
                    "",
                    "--set",
                    f"upscale_factor={factor}",
                    "--set",
                    f"creativity={creativity}",
                    "--set",
                    f"overlap={overlap}",
                    "--output",
                    str(native_png),
                ],
                label="CLI generate-image",
                env=cli_env,
            )
        else:
            Image.fromarray(sdk_u8, mode="RGB").save(native_png)

    mark_loaded()

    reference_png = tmp_path / "reference.png"
    with evidence_stage("reference"):
        _run_reference(
            reference_source,
            snapshot,
            lowres_input,
            reference_png,
            tmp_path,
            upscale_factor=factor,
            creativity=creativity,
            overlap=overlap,
        )

    record_evidence("native", {"image": native_png, "output_size": [out_w, out_h]})
    record_evidence("reference", {"image": reference_png, "output_size": [out_w, out_h]})

    native_rgb = _rgb_samples(native_png, out_w, out_h)
    reference_rgb = _rgb_samples(reference_png, out_w, out_h)
    sdk_rgb = sdk_u8.astype(np.float64)

    delta = native_rgb - reference_rgb
    mse = float(np.mean(delta * delta))
    psnr_db = 99.0 if mse == 0.0 else float(10.0 * math.log10((255.0 * 255.0) / mse))
    mean_abs_err = float(np.mean(np.abs(delta)))
    nat_flat = native_rgb.reshape(-1)
    ref_flat = reference_rgb.reshape(-1)
    cosine_sim = float(
        np.dot(nat_flat, ref_flat)
        / (
            max(float(np.linalg.norm(nat_flat)), 1e-12)
            * max(float(np.linalg.norm(ref_flat)), 1e-12)
        )
    )
    cli_sdk_max_diff = float(np.max(np.abs(native_rgb - sdk_rgb)))
    is_tiled = out_h > TILE_SIZE_HR or out_w > TILE_SIZE_HR
    seam_band_mae = _tile_seam_max_mae(
        delta, out_h=out_h, out_w=out_w, factor=factor, overlap=overlap
    )
    if is_tiled:
        assert seam_band_mae is not None, "multi-tile case must produce tile-seam measurements"

    # A case may tighten the parity bounds (the quantized cases do, so that a build with wrong
    # activation scales fails).
    min_psnr_db = float(case.get("min_psnr_db", MIN_PSNR_DB))
    max_mean_abs_error = float(case.get("max_mean_abs_rgb_error", MAX_MEAN_ABS_RGB_ERROR))
    min_cosine = float(case.get("min_cosine_similarity", MIN_COSINE_SIMILARITY))
    thresholds = {
        "rgb_samples_compared": int(delta.size),
        "psnr_db": psnr_db,
        "mean_abs_rgb_error": mean_abs_err,
        "cosine_similarity": cosine_sim,
    }
    if seam_band_mae is not None:
        thresholds["seam_band_max_mae"] = seam_band_mae
    if use_cli:
        thresholds["cli_sdk_max_abs_diff"] = cli_sdk_max_diff
    record_evidence("thresholds", thresholds)

    checks = [
        {
            "name": "psnr_db",
            "label": "RGB PSNR vs upstream reference (dB)",
            "scope": "independent_reference",
            "actual": psnr_db,
            "operator": ">=",
            "expected": min_psnr_db,
            "passed": psnr_db >= min_psnr_db,
        },
        {
            "name": "mean_abs_rgb_error",
            "label": "Mean absolute RGB error (0-255)",
            "scope": "independent_reference",
            "actual": mean_abs_err,
            "operator": "<=",
            "expected": max_mean_abs_error,
            "passed": mean_abs_err <= max_mean_abs_error,
        },
        {
            "name": "cosine_similarity",
            "label": "Flattened RGB cosine similarity",
            "scope": "independent_reference",
            "actual": cosine_sim,
            "operator": ">=",
            "expected": min_cosine,
            "passed": cosine_sim >= min_cosine,
        },
    ]
    if seam_band_mae is not None:
        checks.append(
            {
                "name": "seam_band_max_mae",
                "label": "Max tile-seam band mean abs RGB error (0-255)",
                "scope": "independent_reference",
                "actual": seam_band_mae,
                "operator": "<=",
                "expected": MAX_SEAM_BAND_ABS_RGB_ERROR,
                "passed": seam_band_mae <= MAX_SEAM_BAND_ABS_RGB_ERROR,
            }
        )
    if use_cli:
        checks.append(
            {
                "name": "cli_sdk_max_abs_diff",
                "label": "CLI vs C++ SDK max RGB sample diff",
                "scope": "contract",
                "actual": cli_sdk_max_diff,
                "operator": "<=",
                "expected": MAX_CLI_SDK_ABS_DIFF,
                "passed": cli_sdk_max_diff <= MAX_CLI_SDK_ABS_DIFF,
            }
        )
    record_evidence(
        "reference_comparison",
        {
            "label": "Kandinsky ImageSR 2.0 RGB super-resolution",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_png,
            "reference": reference_png,
            "checks": checks,
        },
    )
    assert all(check["passed"] for check in checks), checks
