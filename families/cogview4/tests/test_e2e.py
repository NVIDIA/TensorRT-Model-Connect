# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native CLI + C/C++ SDK, and official-reference E2E for CogView4."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path, PurePosixPath

import numpy as np
import pytest

from families.cogview4.tests.image_checks import (
    layout_correlation,
    load_png_float,
    png_levels,
    psnr_db,
    spatial_std,
    to_png_bytes,
    windowed_ssim,
)
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, mark_loaded, record_evidence

FAMILY = "cogview4"
TASKS = frozenset({"text_to_image"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
LATENT_CHANNELS = 16
VAE_SCALE_FACTOR = 8
IMAGE_CHANNELS = 3
SDK_LANGUAGES = ("c", "cpp")

# Thresholds enforcing PSNR, windowed SSIM, block-mean layout correlation, and non-flat spatial
# variance against the official BF16 CogView4Pipeline from shared initial latents.
# Synthetic per-engine FP32 numerical tolerances (< 1e-4 max abs diff) are tested in test_engine_parity.py.
DEFAULT_THRESHOLDS = {
    "min_psnr_db": 18.0,
    "min_ssim": 0.80,
    "ssim_window": 8,
    "min_layout_correlation": 0.92,
    "layout_block_size": 32,
    "min_spatial_std": 0.10,
}

PARITY_CHECKS = (
    ("psnr_db", "PSNR (dB)", ">=", "min_psnr_db"),
    ("ssim", "Windowed SSIM", ">=", "min_ssim"),
    ("layout_correlation", "Layout correlation of block means", ">=", "min_layout_correlation"),
)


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


def _parse_filters(config) -> tuple[set[str], set[str]]:
    raw_models = config.getoption("--e2e-model") or []
    models_file = config.getoption("--e2e-models-file")
    raw_tcs = config.getoption("--e2e-testcase") or []

    model_filters: set[str] = set()
    for raw in raw_models:
        model_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if (raw_models or models_file) and not model_filters:
        raise pytest.UsageError("--e2e-model / --e2e-models-file resolved to an empty filter")

    testcase_filters: set[str] = set()
    for raw in raw_tcs:
        testcase_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    if raw_tcs and not testcase_filters:
        raise pytest.UsageError("--e2e-testcase resolved to an empty filter")
    return model_filters, testcase_filters


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters, testcase_filters = _parse_filters(config)
    if not model_filters and not testcase_filters:
        return sorted(CASES), False
    selected = []
    family_named = FAMILY in model_filters or any(
        f in CASES or any(f == m["name"] for _, m, _ in CASES.values()) for f in model_filters
    )
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or manifest["name"] in model_filters
        )
        tc_match = not testcase_filters or name in testcase_filters
        if model_match and tc_match:
            selected.append(name)
    if family_named and not selected:
        raise pytest.UsageError(
            f"{FAMILY} selected by --e2e-model={sorted(model_filters)} "
            f"but no case matched --e2e-testcase={sorted(testcase_filters)}"
        )
    return sorted(selected), bool(testcase_filters and not model_filters and not selected)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "case_name" not in metafunc.fixturenames:
        return
    selected, unmatched_tc_only = _selected_cases(metafunc.config)
    if unmatched_tc_only:
        metafunc.parametrize("case_name", [pytest.param("__unmatched__", id="unmatched-selection")])
    else:
        metafunc.parametrize("case_name", selected)


def _required_path(env_name: str) -> Path:
    raw = os.environ.get(env_name)
    if not raw:
        raise RuntimeError(f"environment variable {env_name} must be set for CogView4 E2E")
    path = Path(raw)
    if not path.exists():
        raise FileNotFoundError(f"{env_name}={path} does not exist")
    return path


def _resolve_checkpoint(manifest: dict) -> Path:
    override = os.environ.get("TRTMC_COGVIEW4_MODEL_DIR")
    if override:
        path = Path(override)
        if not path.is_dir():
            raise FileNotFoundError(f"TRTMC_COGVIEW4_MODEL_DIR={path} is not a directory")
        return path
    from huggingface_hub import snapshot_download

    hf_id = str(manifest["hf_id"])
    hf_rev = str(manifest["hf_revision"])
    return Path(
        snapshot_download(repo_id=hf_id, revision=hf_rev, local_files_only=True, token=False)
    )


def _run_json(cmd: list[str]) -> dict:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(
            f"command failed (rc={proc.returncode}): {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert lines, f"no JSON output from {' '.join(cmd)}\nstderr:\n{proc.stderr}"
    return json.loads(lines[-1])


def _run_sdk_stream(cmd: list[str], expected_floats: int) -> tuple[dict, np.ndarray]:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        err_txt = proc.stderr.decode("utf-8", errors="replace")
        raise AssertionError(
            f"SDK command failed (rc={proc.returncode}): {' '.join(cmd)}\n{err_txt}"
        )
    nl = proc.stdout.find(b"\n")
    assert nl > 0, f"missing JSON header newline from {' '.join(cmd)}"
    meta = json.loads(proc.stdout[:nl].decode("utf-8"))
    raw_bytes = proc.stdout[nl + 1 :]
    assert len(raw_bytes) == expected_floats * 4, (
        f"expected {expected_floats * 4} float32 bytes, got {len(raw_bytes)}"
    )
    return meta, np.frombuffer(raw_bytes, dtype=np.float32).copy()


def _run_reference(
    checkpoint_dir: Path,
    prompt: str,
    negative_prompt: str,
    height: int,
    width: int,
    max_sequence_length: int,
    num_steps: int,
    cfg_scale: float,
    initial_latents: np.ndarray,
    seed: int,
) -> np.ndarray:
    import gc

    import torch
    from diffusers import CogView4Pipeline

    pipe = CogView4Pipeline.from_pretrained(
        str(checkpoint_dir),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        use_safetensors=True,
    )
    pipe.to("cuda")
    try:
        latents_t = torch.from_numpy(initial_latents).to(device="cuda", dtype=torch.float32)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        with torch.no_grad():
            out = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                max_sequence_length=max_sequence_length,
                num_inference_steps=num_steps,
                guidance_scale=cfg_scale,
                latents=latents_t,
                generator=gen,
                output_type="np",
            )
        assert len(out.images) == 1, f"expected 1 reference image, got {len(out.images)}"
        img = np.asarray(out.images[0], dtype=np.float32)
        assert img.shape == (height, width, IMAGE_CHANNELS)
        assert np.all(np.isfinite(img))
        assert np.all((img >= -1e-4) & (img <= 1.0 + 1e-4))
        return png_levels(img)
    finally:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _metrics(actual: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    return {
        "psnr_db": psnr_db(actual, reference),
        "ssim": windowed_ssim(actual, reference, window=int(DEFAULT_THRESHOLDS["ssim_window"])),
        "layout_correlation": layout_correlation(
            actual, reference, block=int(DEFAULT_THRESHOLDS["layout_block_size"])
        ),
    }


def _assert_parity(
    label: str,
    actual: np.ndarray,
    reference: np.ndarray,
    actual_png: Path,
    ref_png: Path,
) -> dict[str, float]:
    vals = _metrics(actual, reference)
    checks = []
    for metric_key, title, op, limit_key in PARITY_CHECKS:
        expected = float(DEFAULT_THRESHOLDS[limit_key])
        actual_val = vals[metric_key]
        passed = actual_val >= expected if op == ">=" else actual_val <= expected
        checks.append(
            {
                "name": metric_key,
                "label": title,
                "scope": "independent_reference",
                "actual": actual_val,
                "operator": op,
                "expected": expected,
                "passed": passed,
            }
        )
    if evidence_enabled():
        record_evidence(
            "reference_comparison",
            {
                "label": label,
                "scope": "independent_reference",
                "enforced": True,
                "native": actual_png,
                "reference": ref_png,
                "checks": checks,
            },
        )
    for row in checks:
        assert row["passed"], (
            f"{label} failed {row['label']}: {row['actual']:.4f} {row['operator']} {row['expected']}"
        )
    return vals


@pytest.mark.e2e
@pytest.mark.gpu
@pytest.mark.trt
def test_e2e(case_name: str, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    if case_name == "__unmatched__":
        _, tc_filters = _parse_filters(request.config)
        other_cases = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if (
                item.get_closest_marker("e2e") is not None
                or "e2e" in str(getattr(item, "originalname", item.name))
            )
            and hasattr(item, "callspec")
            and "case_name" in item.callspec.params
            and item.callspec.params.get("case_name") != "__unmatched__"
        }
        if not (tc_filters & other_cases):
            raise pytest.UsageError(
                f"--e2e-testcase={sorted(tc_filters)} matched no collected E2E case"
            )
        pytest.skip(f"--e2e-testcase={sorted(tc_filters)} owned by another family")

    _, manifest, case = CASES[case_name]
    height = int(manifest["image_height"])
    width = int(manifest["image_width"])
    max_seq = int(manifest["max_sequence_length"])
    precision = str(manifest["precision"])
    tp_size = int(manifest["tensor_parallel_size"])
    prompt = str(case["prompt"])
    negative_prompt = str(case["negative_prompt"])
    num_steps = int(case["num_inference_steps"])
    cfg_scale = float(case["cfg_scale"])
    seed = int(case["seed"])
    _ref_prec = str(case["reference_precision"])
    assert _ref_prec == "bf16"

    binary = _required_path("TRTMC_BINARY")
    runtime_root = _required_path("TRTMC_RUNTIME_ROOT")
    build_dir = _required_path("TRTMC_NATIVE_BUILD_DIR")
    checkpoint_dir = _resolve_checkpoint(manifest)

    latent_shape = (1, LATENT_CHANNELS, height // VAE_SCALE_FACTOR, width // VAE_SCALE_FACTOR)
    rng = np.random.default_rng(seed)
    initial_latents = rng.standard_normal(latent_shape).astype(np.float32)
    latents_path = tmp_path / "initial_latents.f32"
    initial_latents.tofile(latents_path)

    if evidence_enabled():
        record_evidence(
            "inputs",
            {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "initial_latents": latents_path,
                "latent_shape": list(latent_shape),
                "height": height,
                "width": width,
                "max_sequence_length": max_seq,
                "num_inference_steps": num_steps,
                "cfg_scale": cfg_scale,
                "seed": seed,
            },
        )

    bundle_name = str(manifest["bundle"])
    assert (
        PurePosixPath(bundle_name).name == bundle_name
        and "\\" not in bundle_name
        and bundle_name not in {"", ".", ".."}
        and bundle_name.endswith(".bundle")
    )
    bundle_path = tmp_path / bundle_name
    with evidence_stage("build"):
        build(
            BuildRequest(
                family=FAMILY,
                model_dir=str(checkpoint_dir),
                output_path=str(bundle_path),
                task=str(manifest["task"]),
                precision=precision,
                image_height=height,
                image_width=width,
                max_sequence_length=max_seq,
                tensor_parallel_size=tp_size,
            )
        )
    assert bundle_path.is_file()

    # Load all three native engines and create execution contexts before mark_loaded() so
    # TRTMC_E2E_STOP_AFTER=loaded toolchain sweeps stop without running full inference/reference.
    cpp_consumer = build_dir / f"test_{FAMILY}_sdk_cpp"
    if not cpp_consumer.is_file():
        raise FileNotFoundError(f"missing public SDK consumer {cpp_consumer}")
    with evidence_stage("load"):
        load_meta = _run_json(
            [str(cpp_consumer), str(bundle_path), str(runtime_root), "--load-only"]
        )
    assert load_meta.get("loaded") is True
    mark_loaded()

    # 1. Native CLI with shared initial latents
    cli_png = tmp_path / "native_cli.png"
    cli_cmd = [
        str(binary),
        "generate-image",
        str(bundle_path),
        "--runtime-root",
        str(runtime_root),
        "--prompt",
        prompt,
        "--initial-latents-raw",
        str(latents_path),
        "--set",
        f"num_steps={num_steps}",
        "--set",
        f"cfg_scale={cfg_scale}",
        "--set",
        f"negative_prompt={negative_prompt}",
        "--set",
        f"seed={seed}",
        "--output",
        str(cli_png),
    ]
    with evidence_stage("native_cli"):
        cli_meta = _run_json(cli_cmd)
    assert int(cli_meta["height"]) == height and int(cli_meta["width"]) == width
    cli_img = load_png_float(cli_png)

    # 2. Public C and C++ SDK consumers (stream header + float32 pixels over stdout)
    sdk_imgs: dict[str, tuple[np.ndarray, Path]] = {}
    sdk_raw: dict[str, np.ndarray] = {}
    for lang in SDK_LANGUAGES:
        consumer = build_dir / f"test_{FAMILY}_sdk_{lang}"
        if not consumer.is_file():
            raise FileNotFoundError(f"missing public SDK consumer {consumer}")
        with evidence_stage(f"native_sdk_{lang}"):
            meta, raw_flat = _run_sdk_stream(
                [
                    str(consumer),
                    str(bundle_path),
                    str(runtime_root),
                    prompt,
                    negative_prompt,
                    str(latents_path),
                    str(num_steps),
                    str(cfg_scale),
                    str(seed),
                ],
                height * width * IMAGE_CHANNELS,
            )
        assert (
            int(meta["height"]) == height
            and int(meta["width"]) == width
            and int(meta["channels"]) == IMAGE_CHANNELS
        )
        raw_pixels = raw_flat.reshape(height, width, IMAGE_CHANNELS)
        assert np.all(np.isfinite(raw_pixels))
        assert np.all((raw_pixels >= 0.0) & (raw_pixels <= 1.0))
        sdk_raw[lang] = raw_pixels
        img = png_levels(raw_pixels)
        out_png = tmp_path / f"native_sdk_{lang}.png"
        out_png.write_bytes(to_png_bytes(img))
        sdk_imgs[lang] = (img, out_png)
        # Enforce <= 1 uint8 PNG level max difference and >= 60 dB PSNR across separate CLI/SDK processes.
        assert np.max(np.abs(img - cli_img)) <= (1.0 / 255.0 + 1e-5)
        assert psnr_db(img, cli_img) >= 60.0
    assert np.max(np.abs(sdk_raw["c"] - sdk_raw["cpp"])) < 1e-3
    assert psnr_db(sdk_imgs["c"][0], sdk_imgs["cpp"][0]) >= 60.0

    # 3. Official Diffusers reference
    with evidence_stage("reference"):
        ref_img = _run_reference(
            checkpoint_dir,
            prompt,
            negative_prompt,
            height,
            width,
            max_seq,
            num_steps,
            cfg_scale,
            initial_latents,
            seed,
        )
    ref_png = tmp_path / "reference.png"
    ref_png.write_bytes(to_png_bytes(ref_img))
    assert spatial_std(ref_img) >= DEFAULT_THRESHOLDS["min_spatial_std"]

    # 3. Record visual evidence and enforce parity against official CogView4Pipeline
    if evidence_enabled():
        record_evidence("native", {"image": cli_png})
        record_evidence("reference", {"image": ref_png})
        record_evidence(
            "views",
            [
                {"title": "Native CLI image", "image": cli_png},
                {"title": "Native C SDK image", "image": sdk_imgs["c"][1]},
                {"title": "Native C++ SDK image", "image": sdk_imgs["cpp"][1]},
                {"title": "Official CogView4Pipeline reference", "image": ref_png},
            ],
        )

    cli_vals = _assert_parity(
        "CLI vs official CogView4Pipeline", cli_img, ref_img, cli_png, ref_png
    )
    print(f"[cogview4 E2E] {case_name} CLI vs reference: {cli_vals}")
    for lang in SDK_LANGUAGES:
        img, out_png = sdk_imgs[lang]
        sdk_vals = _assert_parity(
            f"{lang.upper()} SDK vs official CogView4Pipeline", img, ref_img, out_png, ref_png
        )
        print(f"[cogview4 E2E] {case_name} {lang.upper()} SDK vs reference: {sdk_vals}")

    # 4. Exercise seed-initialized default path: deterministic for same seed, distinct across seeds
    seeded_png = tmp_path / "native_seeded.png"
    seeded_repeat_png = tmp_path / "native_seeded_repeat.png"
    seeded_other_png = tmp_path / "native_seeded_other.png"
    for target_png, cur_seed in (
        (seeded_png, seed),
        (seeded_repeat_png, seed),
        (seeded_other_png, seed + 1),
    ):
        _run_json(
            [
                str(binary),
                "generate-image",
                str(bundle_path),
                "--runtime-root",
                str(runtime_root),
                "--prompt",
                prompt,
                "--set",
                "num_steps=4",
                "--set",
                f"seed={cur_seed}",
                "--output",
                str(target_png),
            ]
        )
    seeded_img = load_png_float(seeded_png)
    seeded_repeat_img = load_png_float(seeded_repeat_png)
    seeded_other_img = load_png_float(seeded_other_png)
    assert seeded_img.shape == (height, width, IMAGE_CHANNELS)
    assert spatial_std(seeded_img) >= DEFAULT_THRESHOLDS["min_spatial_std"]
    assert psnr_db(seeded_img, seeded_repeat_img) >= 60.0
    assert psnr_db(seeded_img, seeded_other_img) < 30.0

    # 5. Reject invalid runtime options cleanly with expected diagnostic
    bad_proc = subprocess.run(
        [
            str(binary),
            "generate-image",
            str(bundle_path),
            "--runtime-root",
            str(runtime_root),
            "--prompt",
            prompt,
            "--set",
            f"height={height + 32}",
            "--output",
            str(tmp_path / "bad.png"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode > 0
    assert "rebuild for another resolution" in bad_proc.stderr
