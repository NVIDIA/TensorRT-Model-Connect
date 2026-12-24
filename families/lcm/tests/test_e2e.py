# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned LCM image generation and scheduler parity through native execution."""

from __future__ import annotations

import json
import math
import os
import subprocess
from functools import cache
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "lcm"
TASKS = frozenset({"image_generation"})
TEST_ROOT = Path(__file__).resolve().parent
# One-step image PSNR against the Diffusers FP32 pipeline. A case may set its own bound
# ("min_psnr"); this is the FP32 default.
MIN_PSNR = 40.0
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


@cache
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
    for role, value in (("native", native), ("reference", reference)):
        if isinstance(value, np.ndarray):
            path = tmp_path / f"{label}-{role}.npz"
            np.savez_compressed(path, output=value)
        else:
            path = tmp_path / f"{label}-{role}.json"
            path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
        paths.append(path)
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "native": paths[0],
            "reference": paths[1],
            "checks": [dict(check, scope="independent_reference") for check in checks],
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
            check=False,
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
        assert completed.returncode == 0, completed.stderr + completed.stdout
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


def test_scheduler_reference(case_name):
    import numpy as np
    import torch
    from diffusers import LCMScheduler

    _, manifest, _ = CASES[case_name]
    directory = _model_dir(manifest)
    _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    helper = _native_test_binary("test_lcm_scheduler")
    assert helper.is_file(), "build the family scheduler test target"
    for steps in (1, 4, 7, 50):
        scheduler = LCMScheduler.from_pretrained(directory / "scheduler")
        scheduler.set_timesteps(steps)
        source = torch.linspace(-0.5, 0.5, 32)
        sample = source.clone()
        epsilon = [torch.sin(torch.arange(32) * 0.1 + i) * 0.01 for i in range(steps)]
        generator = torch.Generator().manual_seed(123)
        noise_generator = torch.Generator().manual_seed(123)
        noises = [torch.randn(32, generator=noise_generator) for _ in range(steps)]
        expected = []
        for timestep, prediction in zip(scheduler.timesteps, epsilon):
            sample = scheduler.step(prediction, timestep, sample, generator=generator).prev_sample
            expected.append(sample.tolist())
        payload = dict(
            alphas=scheduler.alphas_cumprod.tolist(),
            original_steps=scheduler.config.original_inference_steps,
            scaling=scheduler.config.timestep_scaling,
            steps=steps,
            sample=source.tolist(),
            epsilon=[x.tolist() for x in epsilon],
            noise=[x.tolist() for x in noises],
        )
        completed = subprocess.run(
            [str(helper)], input=json.dumps(payload), capture_output=True, text=True, check=False
        )
        assert completed.returncode == 0, completed.stderr
        result = json.loads(completed.stdout)
        assert result["timesteps"] == scheduler.timesteps.tolist()
        np.testing.assert_allclose(result["states"], expected, atol=2e-5, rtol=2e-5)


def test_official_checkpoint_e2e(case_name, tmp_path, monkeypatch):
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
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import LatentConsistencyModelPipeline

    _, manifest, case = CASES[case_name]
    min_psnr = float(case.get("min_psnr", MIN_PSNR))
    with evidence_stage("checkpoint"):
        directory = _model_dir(manifest)
        record_evidence("checkpoint", _checkpoint_identity(manifest, directory))
    binary, runtime_root = _runtime()
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(directory, bundle, manifest)
    record_evidence("bundle", {"path": str(bundle), "manifest": manifest})
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    generator = torch.Generator().manual_seed(case["seed"])
    side = manifest["image_height"] // 8
    latents = torch.randn((1, 4, side, side), generator=generator)
    initial = tmp_path / "latents.f32"
    initial.write_bytes(latents.numpy().astype("<f4").tobytes())
    with evidence_stage("reference"):
        pipeline = LatentConsistencyModelPipeline.from_pretrained(
            directory,
            torch_dtype=torch.float32,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        ).to("cuda")
    with evidence_stage("reference"), torch.no_grad():
        expected = pipeline(
            case["prompt"],
            latents=latents.to("cuda"),
            num_inference_steps=case["num_inference_steps"],
            guidance_scale=case["guidance_scale"],
            height=manifest["image_height"],
            width=manifest["image_width"],
            output_type="np",
        ).images[0]
    record_evidence(
        "inputs",
        {"prompt": case["prompt"], "seed": case["seed"], "initial_latents": latents.numpy()},
    )
    record_evidence(
        "thresholds",
        {
            "one_step_psnr_min": min_psnr,
            "four_step_repeat": "decoded 8-bit PNG pixel equality",
        },
    )
    record_evidence(
        "reference",
        {
            "mode": "diffusers",
            "num_inference_steps": case["num_inference_steps"],
            "image": expected,
        },
    )
    if evidence_enabled():
        reference_path = tmp_path / "reference.png"
        Image.fromarray(np.rint(np.clip(expected, 0, 1) * 255).astype(np.uint8)).save(
            reference_path
        )
        record_evidence("views", [{"title": "One step / reference", "image": reference_path}])
    del pipeline
    torch.cuda.empty_cache()
    # Exercise opening and generation through the public Task SDK as well as the CLI.
    sdk_output = tmp_path / "sdk-image.f32"
    with evidence_stage("runtime"):
        completed = subprocess.run(
            [str(_native_test_binary("test_lcm_runtime")), str(bundle), str(runtime_root)],
            input=json.dumps(
                dict(
                    prompt=case["prompt"],
                    initial_latents=latents.flatten().tolist(),
                    num_steps=case["num_inference_steps"],
                    seed=case["seed"],
                    guidance_scale=case["guidance_scale"],
                    output_path=str(sdk_output),
                )
            ),
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
        record_evidence(
            "native_process",
            {
                "argv": completed.args,
                "stdout": completed.stdout[-4096:],
                "stderr": completed.stderr[-16384:],
                "returncode": completed.returncode,
            },
        )
        assert completed.returncode == 0, completed.stderr + completed.stdout
    with evidence_stage("comparison"):
        dimensions = json.loads(completed.stdout)
        assert (dimensions["height"], dimensions["width"], dimensions["channels"]) == expected.shape
        sdk = np.fromfile(sdk_output, dtype="<f4").reshape(expected.shape)
        assert np.isfinite(sdk).all()
        sdk_mse = float(np.mean((sdk - expected) ** 2))
        sdk_psnr = float("inf") if sdk_mse == 0 else -10 * math.log10(sdk_mse)
        print(f"LCM SDK one-step image PSNR={sdk_psnr:.3f}")
        assert sdk_psnr >= min_psnr, f"LCM SDK image PSNR {sdk_psnr}"
    _record_comparison(
        tmp_path,
        "sdk-one-step-image",
        sdk,
        expected,
        [
            {
                "name": "psnr_below_limit",
                "actual": int(sdk_psnr < min_psnr),
                "operator": "==",
                "expected": 0,
                "passed": sdk_psnr >= min_psnr,
            },
        ],
    )
    images = []
    for steps in (1, 4, 4):
        output = tmp_path / f"native-{len(images)}.png"
        _run_json(
            binary,
            runtime_root,
            bundle,
            case,
            "generate-image",
            "--prompt",
            case["prompt"],
            "--output",
            str(output),
            "--initial-latents-raw",
            str(initial),
            "--num-steps",
            str(steps),
            "--guidance-scale",
            str(case["guidance_scale"]),
            "--seed",
            str(case["seed"]),
        )
        image = np.asarray(Image.open(output).convert("RGB"), dtype=np.float32) / 255
        with evidence_stage("comparison"):
            assert image.shape == expected.shape == (512, 512, 3)
        with evidence_stage("comparison"):
            assert np.isfinite(image).all() and float(image.std()) > 0.05
        record_evidence(
            "native", {"sample": len(images), "num_inference_steps": steps, "image": image}
        )
        record_evidence(
            "views", [{"title": f"Sample {len(images)} / native ({steps} steps)", "image": output}]
        )
        images.append(image)
    mse = float(np.mean((images[0] - expected) ** 2))
    psnr = float("inf") if mse == 0 else -10 * math.log10(mse)
    record_evidence(
        "metrics",
        {
            "one_step_psnr": psnr,
            "one_step_mse": mse,
            "four_step_decoded_png_repeat_equal": bool(np.array_equal(images[1], images[2])),
        },
    )
    with evidence_stage("comparison"):
        assert psnr >= min_psnr, f"LCM one-step image PSNR {psnr}"
    with evidence_stage("comparison"):
        np.testing.assert_array_equal(images[1], images[2])
    with evidence_stage("comparison"):
        assert not np.array_equal(images[0], images[1])
    _record_comparison(
        tmp_path,
        "one-step-image",
        images[0],
        expected,
        [
            {
                "name": "psnr_below_limit",
                "actual": int(psnr < min_psnr),
                "operator": "==",
                "expected": 0,
                "passed": psnr >= min_psnr,
            },
        ],
    )
    print(f"LCM one-step image PSNR={psnr:.3f}; four-step native output is reproducible")


def test_native_clip_tokenizer(case_name, tmp_path):
    from transformers import CLIPTokenizerFast
    from families.lcm.model import _tokenizer_bytes

    _, manifest, _ = CASES[case_name]
    directory = _model_dir(manifest)
    reference = CLIPTokenizerFast.from_pretrained(directory / "tokenizer")
    serialized = tmp_path / "clip.json"
    serialized.write_bytes(_tokenizer_bytes(directory))
    validation = subprocess.run(
        [str(_native_test_binary("test_lcm_tokenizer"))],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert validation.returncode == 0, validation.stderr
    texts = [
        "a1b",
        "a١b",
        "CAFÉ",
        "café",
        "cafe\u0301",
        "a\u2003b",
        "a b",
        "<|startoftext|>",
        "<|STARTOFTEXT|>",
    ]
    completed = subprocess.run(
        [str(_native_test_binary("test_lcm_tokenizer")), str(serialized)],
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
