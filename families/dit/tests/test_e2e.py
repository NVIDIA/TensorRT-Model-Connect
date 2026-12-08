# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native CLI + C/C++ SDK, and Diffusers DiTPipeline E2E for DiT."""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from families.dit.checkpoint import (
    MAX_CHECKPOINT_BYTES,
    _inspect_zip_header_only,
    _stream_storage_slices,
    _validate_zip_eocd_bounds,
)
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, mark_loaded, record_evidence

pytestmark = [pytest.mark.gpu, pytest.mark.trt, pytest.mark.e2e]

FAMILY = "dit"
TASKS = frozenset({"text_to_image"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
ELSEWHERE = "__dit_other_family__"

# Minimum image-quality parity thresholds against the independent FP32 Diffusers
# DiTPipeline reference initialized from the exact same float32 initial_latents
# (25 leading-spacing DDIM steps, guidance_scale=4.0).
MIN_PSNR_DB_BY_PRECISION = {
    "fp32": 60.0,
    "bf16": 38.0,
    "fp16": 45.0,
}
MIN_SSIM_BY_PRECISION = {
    "fp32": 0.999,
    "bf16": 0.99,
    "fp16": 0.995,
}
MAX_SDK_U8_DIFF = 1


def _load_cases() -> dict[str, tuple[dict, dict]]:
    cases: dict[str, tuple[dict, dict]] = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in cases
            cases[name] = (manifest, case)
    return cases


CASES = _load_cases()


def _names(values) -> set[str]:
    return {item.strip() for raw in values or [] for item in str(raw).split(",") if item.strip()}


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    raw_models = config.getoption("--e2e-model")
    raw_cases = config.getoption("--e2e-testcase")
    models = _names(raw_models)
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        lines = Path(models_file).read_text(encoding="utf-8").splitlines()
        file_models = {
            line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")
        }
        if not file_models:
            raise pytest.UsageError(f"--e2e-models-file={models_file} selected no models")
        models.update(file_models)
    if raw_models and not models:
        raise pytest.UsageError("--e2e-model must name at least one non-empty model")
    cases = _names(raw_cases)
    if raw_cases and not cases:
        raise pytest.UsageError("--e2e-testcase must name at least one non-empty testcase")

    manifest_names = {m["name"] for m, _ in CASES.values()}
    owned_models = {FAMILY, *manifest_names, *CASES}

    if not models and not cases:
        params = [
            pytest.param(name, marks=pytest.mark.skip(reason="select DiT E2E explicitly"))
            for name in sorted(CASES)
        ]
    elif models and not (models & owned_models):
        params = []
    else:
        selected = [
            name
            for name, (manifest, _) in sorted(CASES.items())
            if (not models or FAMILY in models or manifest["name"] in models or name in models)
            and (not cases or name in cases)
        ]
        if selected:
            params = selected
        elif models:
            raise pytest.UsageError(
                f"DiT selectors matched no case: --e2e-model={sorted(models)} "
                f"--e2e-testcase={sorted(cases)}"
            )
        else:
            params = [ELSEWHERE]
    metafunc.parametrize("case_name", params)


def _require_known_case(case_name: str, request: pytest.FixtureRequest) -> None:
    requested = _names(request.config.getoption("--e2e-testcase"))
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


def _required_path(env_name: str) -> Path:
    value = os.environ.get(env_name)
    assert value, f"selected {FAMILY} E2E requires {env_name}"
    path = Path(value)
    assert path.exists(), f"{env_name}={path} does not exist"
    return path


def _resolve_checkpoint(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download

    hf_id = str(manifest["hf_id"])
    hf_rev = str(manifest["hf_revision"])
    try:
        return Path(
            snapshot_download(repo_id=hf_id, revision=hf_rev, local_files_only=True, token=False)
        )
    except Exception:
        if os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}:
            raise
        return Path(
            snapshot_download(repo_id=hf_id, revision=hf_rev, local_files_only=False, token=False)
        )


def _box_muller_latents(seed: int, shape: tuple[int, ...]) -> np.ndarray:
    rng = np.random.RandomState(seed)
    count = int(np.prod(shape))
    pairs = (count + 1) // 2
    raw = rng.randint(0, 1 << 32, size=pairs * 2, dtype=np.uint64).astype(np.float64)
    u = (raw[0::2] + 0.5) / 4294967296.0
    v = (raw[1::2] + 0.5) / 4294967296.0
    radius = np.sqrt(-2.0 * np.log(u))
    angle = 2.0 * np.pi * v
    out = np.empty(pairs * 2, dtype=np.float32)
    out[0::2] = (radius * np.cos(angle)).astype(np.float32)
    out[1::2] = (radius * np.sin(angle)).astype(np.float32)
    return out[:count].reshape(shape)


def _windowed_ssim(a_u8: np.ndarray, b_u8: np.ndarray, window: int = 8) -> float:
    a = a_u8.astype(np.float64) / 255.0
    b = b_u8.astype(np.float64) / 255.0
    h, w, c = a.shape
    a_blocks = a[: (h // window) * window, : (w // window) * window, :].reshape(
        h // window, window, w // window, window, c
    )
    b_blocks = b[: (h // window) * window, : (w // window) * window, :].reshape(
        h // window, window, w // window, window, c
    )
    a_blocks = a_blocks.transpose(0, 2, 4, 1, 3).reshape(-1, window * window)
    b_blocks = b_blocks.transpose(0, 2, 4, 1, 3).reshape(-1, window * window)
    mu_a = a_blocks.mean(axis=1)
    mu_b = b_blocks.mean(axis=1)
    var_a = ((a_blocks - mu_a[:, None]) ** 2).mean(axis=1)
    var_b = ((b_blocks - mu_b[:, None]) ** 2).mean(axis=1)
    cov = ((a_blocks - mu_a[:, None]) * (b_blocks - mu_b[:, None])).mean(axis=1)
    c1 = 0.01**2
    c2 = 0.03**2
    ssim = ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    )
    return float(np.mean(ssim))


def _psnr_db(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
    diff = a_u8.astype(np.float64) - b_u8.astype(np.float64)
    mse = float(np.mean(diff * diff))
    return float(10.0 * np.log10((255.0**2) / max(mse, 1e-12)))


def _export_safetensors_snapshot(src_dir: Path, dst_dir: Path) -> Path:
    """Convert a validated ``.bin`` snapshot to ``.safetensors`` without ``torch.load``."""
    import torch
    from safetensors.torch import save_file

    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_dir / "model_index.json", dst_dir / "model_index.json")
    (dst_dir / "scheduler").mkdir(exist_ok=True)
    shutil.copyfile(
        src_dir / "scheduler" / "scheduler_config.json",
        dst_dir / "scheduler" / "scheduler_config.json",
    )
    for sub in ("transformer", "vae"):
        (dst_dir / sub).mkdir(exist_ok=True)
        shutil.copyfile(src_dir / sub / "config.json", dst_dir / sub / "config.json")
        bin_path = src_dir / sub / "diffusion_pytorch_model.bin"
        tensors: dict[str, torch.Tensor] = {}
        with bin_path.open("rb") as handle:
            stat = os.fstat(handle.fileno())
            assert 0 < stat.st_size <= MAX_CHECKPOINT_BYTES
            _validate_zip_eocd_bounds(handle, stat.st_size, bin_path.name)
            with zipfile.ZipFile(handle, mode="r") as archive:
                raw_header, storage_filenames, _storage_bytes = _inspect_zip_header_only(
                    archive, bin_path.name
                )
                grouped: dict[str, list[tuple[int, int, str, tuple[int, ...], object]]] = {}
                for key, (shape, dtype, sk, boff, blen) in raw_header.items():
                    if blen == 0:
                        tensors[key] = torch.zeros(shape, dtype=dtype)
                    else:
                        grouped.setdefault(sk, []).append((boff, blen, key, shape, dtype))
                for sk, reqs in grouped.items():
                    for key, shape, dtype, raw in _stream_storage_slices(
                        archive, storage_filenames[sk], reqs
                    ):
                        t = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(shape).clone()
                        assert torch.isfinite(t).all()
                        tensors[key] = t
        save_file(tensors, str(dst_dir / sub / "diffusion_pytorch_model.safetensors"))
    return dst_dir


def _run_diffusers_reference(
    checkpoint_dir: Path,
    prompt: str,
    num_steps: int,
    guidance_scale: float,
    initial_latents: np.ndarray,
    output_png: Path,
) -> None:
    import diffusers.pipelines.dit.pipeline_dit as dit_mod
    import torch
    from diffusers import DiTPipeline

    sf_dir = output_png.parent / "safetensors_ref_snapshot"
    if not (sf_dir / "vae" / "diffusion_pytorch_model.safetensors").is_file():
        _export_safetensors_snapshot(checkpoint_dir, sf_dir)

    tf32_matmul = torch.backends.cuda.matmul.allow_tf32
    tf32_cudnn = torch.backends.cudnn.allow_tf32
    orig_randn = dit_mod.randn_tensor
    pipe = None
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        def fixed_randn(shape, generator=None, device=None, dtype=None, layout=None):
            assert tuple(shape) == initial_latents.shape
            return torch.from_numpy(initial_latents).to(device=device, dtype=dtype)

        dit_mod.randn_tensor = fixed_randn
        pipe = DiTPipeline.from_pretrained(
            str(sf_dir),
            torch_dtype=torch.float32,
            local_files_only=True,
            use_safetensors=True,
        )
        pipe.to("cuda")
        class_ids = pipe.get_label_ids([prompt])
        with torch.no_grad():
            images = pipe(
                class_labels=class_ids,
                guidance_scale=guidance_scale,
                num_inference_steps=num_steps,
                output_type="np",
            ).images
        h, w = initial_latents.shape[2] * 8, initial_latents.shape[3] * 8
        assert isinstance(images, np.ndarray) and images.shape == (1, h, w, 3)
        assert np.isfinite(images).all()
        assert float(images.min()) >= 0.0 and float(images.max()) <= 1.0
        ref_u8 = np.rint(images[0] * 255.0).astype(np.uint8)
        Image.fromarray(ref_u8).save(output_png)
    finally:
        dit_mod.randn_tensor = orig_randn
        torch.backends.cuda.matmul.allow_tf32 = tf32_matmul
        torch.backends.cudnn.allow_tf32 = tf32_cudnn
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def built_bundles(tmp_path_factory):
    cache: dict[str, tuple[Path, Path]] = {}

    def get_bundle(manifest: dict) -> tuple[Path, Path]:
        key = str(manifest["name"])
        if key not in cache:
            model_dir = _resolve_checkpoint(manifest)
            bundle_path = tmp_path_factory.mktemp(f"dit_{manifest['precision']}") / str(
                manifest["bundle"]
            )
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=model_dir,
                        output_path=bundle_path,
                        family=FAMILY,
                        task=str(manifest["task"]),
                        precision=str(manifest["precision"]),
                        image_height=int(manifest["image_height"]),
                        image_width=int(manifest["image_width"]),
                        tensor_parallel_size=int(manifest["tensor_parallel_size"]),
                    )
                )
            cache[key] = (model_dir, bundle_path)
        return cache[key]

    return get_bundle


def test_e2e(case_name: str, tmp_path: Path, request: pytest.FixtureRequest, built_bundles) -> None:
    _require_known_case(case_name, request)
    manifest, case = CASES[case_name]
    precision = str(manifest["precision"])
    height = int(manifest["image_height"])
    width = int(manifest["image_width"])
    prompt = str(case["prompt"])
    num_steps = int(case["num_inference_steps"])
    guidance_scale = float(case["guidance_scale"])
    seed = int(case["seed"])

    binary = _required_path("TRTMC_BINARY")
    runtime_root = _required_path("TRTMC_RUNTIME_ROOT")
    native_dir = _required_path("TRTMC_NATIVE_BUILD_DIR")

    model_dir, bundle_path = built_bundles(manifest)

    latent_shape = (1, 4, height // 8, width // 8)
    initial_latents = _box_muller_latents(seed, latent_shape)
    latents_path = tmp_path / "initial_latents.f32"
    initial_latents.astype("<f4").tofile(latents_path)

    record_evidence(
        "inputs",
        {
            "prompt": prompt,
            "seed": seed,
            "num_inference_steps": num_steps,
            "guidance_scale": guidance_scale,
            "precision": precision,
            "initial_latents": latents_path,
        },
    )

    native_png = tmp_path / "native.png"
    cli_cmd = [
        str(binary),
        "generate-image",
        str(bundle_path),
        "--runtime-root",
        str(runtime_root),
        "--prompt",
        prompt,
        "--num-steps",
        str(num_steps),
        "--guidance-scale",
        str(guidance_scale),
        "--seed",
        str(seed),
        "--initial-latents-raw",
        str(latents_path),
        "--output",
        str(native_png),
    ]
    with evidence_stage("native"):
        completed = subprocess.run(
            cli_cmd, capture_output=True, text=True, check=False, timeout=600
        )
    assert completed.returncode == 0, (
        f"CLI generate-image failed (rc={completed.returncode}):\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    cli_meta = json.loads(completed.stdout.strip().splitlines()[-1])
    assert cli_meta["height"] == height and cli_meta["width"] == width
    mark_loaded()

    # Verify native rejection of out-of-vocabulary natural-language prompts with expected diagnostic.
    bad_out = tmp_path / "rejected.png"
    bad_proc = subprocess.run(
        [
            str(binary),
            "generate-image",
            str(bundle_path),
            "--runtime-root",
            str(runtime_root),
            "--prompt",
            "not an imagenet class sentence",
            "--output",
            str(bad_out),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    bad_has_diag = "ImageNet" in bad_proc.stderr
    record_evidence(
        "invalid_prompt_rejection",
        {
            "prompt": "not an imagenet class sentence",
            "returncode": bad_proc.returncode,
            "diagnostic": bad_proc.stderr.strip(),
            "has_expected_diagnostic": bad_has_diag,
        },
    )

    # Verify both public C11 and C++17 Task SDK consumers produce matching float32 RGB HWC pixels,
    # and verify the seed-only CLI path (omitting --initial-latents-raw) matches Box-Muller latents.
    with Image.open(native_png) as native_img:
        native_u8 = np.asarray(native_img)
    assert native_u8.shape == (height, width, 3)

    seed_only_png: Path | None = None
    seed_diff: int | None = None
    if precision == "fp32":
        seed_only_png = tmp_path / "seed_only.png"
        seed_proc = subprocess.run(
            [
                str(binary),
                "generate-image",
                str(bundle_path),
                "--runtime-root",
                str(runtime_root),
                "--prompt",
                prompt,
                "--num-steps",
                str(num_steps),
                "--guidance-scale",
                str(guidance_scale),
                "--seed",
                str(seed),
                "--output",
                str(seed_only_png),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
        assert seed_proc.returncode == 0, f"seed-only CLI failed:\n{seed_proc.stderr}"
        with Image.open(seed_only_png) as seed_img:
            seed_u8 = np.asarray(seed_img)
        assert seed_u8.shape == (height, width, 3)
        seed_diff = int(np.max(np.abs(seed_u8.astype(np.int32) - native_u8.astype(np.int32))))

    sdk_max_u8_diffs: dict[str, int] = {}
    sdk_png_paths: dict[str, Path] = {}
    sdk_f32_arrays: dict[str, np.ndarray] = {}
    for lang in ("c", "cpp"):
        sdk_bin = native_dir / f"test_dit_sdk_{lang}"
        assert sdk_bin.is_file(), f"missing SDK consumer binary: {sdk_bin}"
        pixels_f32 = tmp_path / f"sdk_{lang}.f32"
        sdk_proc = subprocess.run(
            [
                str(sdk_bin.resolve()),
                str(bundle_path.resolve()),
                str(runtime_root.resolve()),
                prompt,
                str(latents_path.resolve()),
                str(initial_latents.size),
                str(num_steps),
                str(guidance_scale),
                str(seed),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
        assert sdk_proc.returncode == 0, f"SDK {lang} failed:\n{sdk_proc.stderr}"
        sdk_meta = json.loads(sdk_proc.stdout.strip().splitlines()[-1])
        assert sdk_meta == {
            "task": "text_to_image",
            "height": height,
            "width": width,
            "channels": 3,
        }
        sdk_pixels = np.fromfile(pixels_f32, dtype="<f4").reshape(height, width, 3)
        assert np.isfinite(sdk_pixels).all()
        assert float(sdk_pixels.min()) >= 0.0 and float(sdk_pixels.max()) <= 1.0
        sdk_f32_arrays[lang] = sdk_pixels
        sdk_u8 = np.rint(sdk_pixels * 255.0).astype(np.uint8)
        sdk_png = tmp_path / f"sdk_{lang}.png"
        Image.fromarray(sdk_u8).save(sdk_png)
        sdk_png_paths[lang] = sdk_png
        max_u8_diff = int(np.max(np.abs(sdk_u8.astype(np.int32) - native_u8.astype(np.int32))))
        sdk_max_u8_diffs[lang] = max_u8_diff

    sdk_c_vs_cpp_f32 = float(np.max(np.abs(sdk_f32_arrays["c"] - sdk_f32_arrays["cpp"])))

    native_record: dict[str, object] = {
        "image": native_png,
        "sdk_c_image": sdk_png_paths["c"],
        "sdk_cpp_image": sdk_png_paths["cpp"],
        "sdk_c_max_u8_diff": sdk_max_u8_diffs["c"],
        "sdk_cpp_max_u8_diff": sdk_max_u8_diffs["cpp"],
        "sdk_c_vs_cpp_max_f32_diff": sdk_c_vs_cpp_f32,
        "argv": cli_cmd,
        "prompt": prompt,
        "precision": precision,
    }
    if seed_only_png is not None:
        native_record["seed_only_image"] = seed_only_png
        native_record["seed_only_max_u8_diff"] = seed_diff
    record_evidence("native", native_record)

    reference_png = tmp_path / "reference.png"
    with evidence_stage("reference"):
        _run_diffusers_reference(
            model_dir, prompt, num_steps, guidance_scale, initial_latents, reference_png
        )
    record_evidence(
        "reference",
        {
            "image": reference_png,
            "implementation": "Diffusers DiTPipeline (FP32)",
            "prompt": prompt,
        },
    )

    with Image.open(reference_png) as ref_img:
        ref_u8 = np.asarray(ref_img)
    assert ref_u8.shape == (height, width, 3)

    native_std = float(native_u8.std())
    ref_std = float(ref_u8.std())
    psnr = _psnr_db(native_u8, ref_u8)
    ssim = _windowed_ssim(native_u8, ref_u8)
    min_psnr = MIN_PSNR_DB_BY_PRECISION[precision]
    min_ssim = MIN_SSIM_BY_PRECISION[precision]

    comparison_checks = [
        {
            "name": "psnr",
            "label": "RGB PSNR (dB)",
            "scope": "independent_reference",
            "actual": psnr,
            "operator": ">=",
            "expected": min_psnr,
            "passed": psnr >= min_psnr,
        },
        {
            "name": "ssim",
            "label": "Windowed SSIM (8x8)",
            "scope": "independent_reference",
            "actual": ssim,
            "operator": ">=",
            "expected": min_ssim,
            "passed": ssim >= min_ssim,
        },
        {
            "name": "sdk_c_max_u8_diff",
            "label": "C11 SDK vs CLI max pixel delta (uint8)",
            "scope": "contract",
            "actual": sdk_max_u8_diffs["c"],
            "operator": "<=",
            "expected": MAX_SDK_U8_DIFF,
            "passed": sdk_max_u8_diffs["c"] <= MAX_SDK_U8_DIFF,
        },
        {
            "name": "sdk_cpp_max_u8_diff",
            "label": "C++17 SDK vs CLI max pixel delta (uint8)",
            "scope": "contract",
            "actual": sdk_max_u8_diffs["cpp"],
            "operator": "<=",
            "expected": MAX_SDK_U8_DIFF,
            "passed": sdk_max_u8_diffs["cpp"] <= MAX_SDK_U8_DIFF,
        },
        {
            "name": "sdk_c_vs_cpp_max_f32_diff",
            "label": "C11 vs C++17 SDK raw float32 max pixel delta",
            "scope": "contract",
            "actual": sdk_c_vs_cpp_f32,
            "operator": "<=",
            "expected": 0.0,
            "passed": sdk_c_vs_cpp_f32 == 0.0,
        },
        {
            "name": "native_pixel_std_above_floor",
            "label": f"Native RGB pixel std ({native_std:.2f}) > 12.0",
            "scope": "contract",
            "actual": 1 if native_std > 12.0 else 0,
            "operator": "==",
            "expected": 1,
            "passed": native_std > 12.0,
        },
        {
            "name": "reference_pixel_std_above_floor",
            "label": f"Reference RGB pixel std ({ref_std:.2f}) > 12.0",
            "scope": "contract",
            "actual": 1 if ref_std > 12.0 else 0,
            "operator": "==",
            "expected": 1,
            "passed": ref_std > 12.0,
        },
        {
            "name": "invalid_prompt_exit_nonzero",
            "label": "Out-of-vocabulary prompt non-zero exit code",
            "scope": "contract",
            "actual": 1 if bad_proc.returncode != 0 else 0,
            "operator": "==",
            "expected": 1,
            "passed": bad_proc.returncode != 0,
        },
        {
            "name": "invalid_prompt_imagenet_diagnostic",
            "label": "Out-of-vocabulary prompt ImageNet diagnostic present",
            "scope": "contract",
            "actual": 1 if bad_has_diag else 0,
            "operator": "==",
            "expected": 1,
            "passed": bad_has_diag,
        },
    ]
    if seed_diff is not None:
        comparison_checks.append(
            {
                "name": "seed_only_max_u8_diff",
                "label": "Seed-only CLI vs initial_latents max pixel delta (uint8)",
                "scope": "contract",
                "actual": seed_diff,
                "operator": "<=",
                "expected": 0,
                "passed": seed_diff == 0,
            }
        )

    record_evidence(
        "reference_comparison",
        {
            "label": f"Class-conditional DiT generation ({prompt!r}, {precision})",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_png,
            "reference": reference_png,
            "checks": comparison_checks,
        },
    )
    assert sdk_max_u8_diffs["c"] <= MAX_SDK_U8_DIFF
    assert sdk_max_u8_diffs["cpp"] <= MAX_SDK_U8_DIFF
    if seed_diff is not None:
        assert seed_diff == 0
    assert bad_proc.returncode != 0 and bad_has_diag
    assert sdk_c_vs_cpp_f32 == 0.0
    assert native_std > 12.0 and ref_std > 12.0
    assert psnr >= min_psnr, f"{case_name}: PSNR {psnr:.2f} dB < {min_psnr:.2f} dB"
    assert ssim >= min_ssim, f"{case_name}: SSIM {ssim:.4f} < {min_ssim:.4f}"
