# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the public TextToVideo Task with the pinned Diffusers pipeline."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "sana_video"
MANIFESTS = {
    case["name"]: path
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
    for case in json.loads(path.read_text(encoding="utf-8"))["testcases"]
}
CASES = tuple(MANIFESTS)
UNMATCHED = "unmatched-testcase-selection"


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = set()
    for item in config.getoption("--e2e-model") or ():
        models.update(value.strip() for value in item.split(",") if value.strip())
    file = config.getoption("--e2e-models-file")
    if file:
        models.update(
            line.strip()
            for line in Path(file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = {
        name.strip()
        for argument in (config.getoption("--e2e-testcase") or ())
        for name in argument.split(",")
        if name.strip()
    }
    if models and not models.intersection({*CASES, FAMILY}):
        metafunc.parametrize("case_name", [])
    elif cases and not cases.intersection(CASES):
        if models:
            raise pytest.UsageError(f"no {FAMILY} testcase matches {', '.join(sorted(cases))}")
        metafunc.parametrize("case_name", [UNMATCHED])
    elif cases or models:
        selected = [
            case
            for case in CASES
            if (not cases or case in cases) and (FAMILY in models or not models or case in models)
        ]
        metafunc.parametrize("case_name", selected)
    else:
        metafunc.parametrize(
            "case_name",
            [
                pytest.param(case, marks=pytest.mark.skip(reason="select a GPU E2E case"))
                for case in CASES
            ],
        )


def _reference(model_dir, prompt_path, latents_path, case, shape):
    import torch
    from diffusers import SanaVideoPipeline

    pipe = SanaVideoPipeline.from_pretrained(
        model_dir, local_files_only=True, torch_dtype=torch.float32
    )
    pipe.text_encoder.to(dtype=torch.bfloat16)
    pipe = pipe.to("cuda")
    frames, height, width, _ = shape
    latents = np.fromfile(latents_path, dtype=np.float32).reshape(
        1, 16, (frames - 1) // 4 + 1, height // 8, width // 8
    )
    with torch.inference_mode(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        result = pipe(
            prompt_path.read_text(encoding="utf-8"),
            negative_prompt=case["negative_prompt"],
            latents=torch.from_numpy(latents).to("cuda"),
            height=height,
            width=width,
            frames=frames,
            num_inference_steps=case["num_steps"],
            guidance_scale=case["guidance_scale"],
            use_resolution_binning=False,
            output_type="np",
        ).frames[0]
    return np.asarray(result)


def _native(bundle, prompt, latents, case, shape, tmp_path):
    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    binary = build_dir / "sana_video_sdk_consumer"
    output = tmp_path / "native.f32"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        path for path in (str(root), env.get("LD_LIBRARY_PATH")) if path
    )
    command = [
        str(binary),
        str(bundle),
        str(root),
        str(prompt),
        str(latents),
        case["negative_prompt"],
        str(case["num_steps"]),
        str(case["guidance_scale"]),
        str(case["fps"]),
        str(output),
    ]
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=7200)
    if result.returncode or not result.stdout.strip():
        pytest.fail(
            f"SANA-Video SDK consumer exited with {result.returncode}: {result.stderr[-4000:]}"
        )
    assert tuple(int(value) for value in result.stdout.splitlines()[-1].split()) == shape[:3]
    return np.fromfile(output, dtype=np.float32).reshape(shape)


def _animation(frames, fps, path):
    from PIL import Image

    pixels = np.rint(np.clip(frames, 0, 1) * 255).astype(np.uint8)
    first, *rest = [Image.fromarray(frame) for frame in pixels]
    first.save(
        path, save_all=True, append_images=rest, duration=round(1000 / fps), loop=0, lossless=True
    )
    return path


def _compare(native, reference, tmp_path, fps, limits):
    assert native.shape == reference.shape
    assert np.isfinite(native).all() and np.isfinite(reference).all()
    mse = np.mean(np.square(native - reference, dtype=np.float64), axis=(1, 2, 3))
    snr = -10 * np.log10(np.maximum(mse, 1e-12))
    minimum = float(np.min(snr))
    mean = float(np.mean(snr))
    # Two NVIDIA Blackwell GPU reruns of the FP32 fixture gave 39.24/43.14 dB (min/mean).
    # Swapping red and blue produced 2.09/2.16 dB, and shifting frames by
    # half their width produced 7.39/7.77 dB on the reference clip.
    measured = {"minimum_psnr": minimum, "mean_psnr": mean}
    if evidence_enabled():
        native_video = _animation(native, fps, tmp_path / "native.webp")
        reference_video = _animation(reference, fps, tmp_path / "diffusers.webp")
        record_evidence("native", {"video": native_video, "shape": native.shape})
        record_evidence("reference", {"video": reference_video, "shape": reference.shape})
        record_evidence(
            "reference_comparison",
            {
                "label": "TextToVideo vs Diffusers SANA-Video, identical prompt file and initial latents",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_video,
                "reference": reference_video,
                "checks": [
                    {
                        "name": name,
                        "label": name.replace("_", " "),
                        "scope": "independent_reference",
                        "metric": name,
                        "actual": value,
                        "operator": ">=",
                        "expected": limits[name],
                        "passed": value >= limits[name],
                    }
                    for name, value in measured.items()
                ],
            },
        )
    frames = f"frame PSNR minimum={minimum:.3f} dB, mean={mean:.3f} dB"
    assert minimum >= limits["minimum_psnr"], frames
    assert mean >= limits["mean_psnr"], frames


def _verify_selected_case(request):
    expected = {
        part.strip()
        for value in request.config.getoption("--e2e-testcase")
        for part in value.split(",")
        if part.strip()
    }
    for item in request.session.items:
        if not (getattr(item, "originalname", None) or "").endswith("e2e"):
            continue
        params = getattr(getattr(item, "callspec", None), "params", {})
        for value in params.values():
            selected = value.get("name") if isinstance(value, dict) else value
            if isinstance(selected, str) and selected != UNMATCHED and selected in expected:
                pytest.skip("selected testcase is owned by another family")
    pytest.fail(f"no collected E2E case matches {', '.join(sorted(expected))}")


def test_sana_video_e2e(case_name, tmp_path, request, monkeypatch):
    if case_name == UNMATCHED:
        _verify_selected_case(request)
    import torch
    from huggingface_hub import snapshot_download

    manifest = json.loads(MANIFESTS[case_name].read_text(encoding="utf-8"))
    assert manifest["trust_remote_code"] is False
    case = next(item for item in manifest["testcases"] if item["name"] == case_name)
    model_dir = Path(
        snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )
    shape = (manifest["video_num_frames"], manifest["image_height"], manifest["image_width"], 3)
    frames, height, width, _ = shape
    bundle = tmp_path / manifest["bundle"]
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text(case["prompt"], encoding="utf-8")
    latent_path = tmp_path / "latents.f32"
    generator = torch.Generator(device="cpu").manual_seed(case["seed"])
    torch.randn(
        (1, 16, (frames - 1) // 4 + 1, height // 8, width // 8), generator=generator
    ).numpy().tofile(latent_path)
    record_evidence(
        "inputs",
        {
            "prompt": prompt_path.read_text(encoding="utf-8"),
            "prompt_file": prompt_path,
            "initial_latents": latent_path,
            "seed": case["seed"],
            "num_steps": case["num_steps"],
            "shape": shape,
            "guidance_scale": case["guidance_scale"],
            "negative_prompt": case["negative_prompt"],
            "fps": case["fps"],
        },
    )
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=FAMILY,
                task="text_to_video",
                precision=manifest["precision"],
                quantization=manifest.get("quantization"),
                tensor_parallel_size=manifest["tensor_parallel_size"],
                image_height=height,
                image_width=width,
                video_num_frames=frames,
            )
        )
    with evidence_stage("native"):
        native = _native(bundle, prompt_path, latent_path, case, shape, tmp_path)
    with evidence_stage("reference"):
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
        reference = _reference(model_dir, prompt_path, latent_path, case, shape)
    limits = {
        "minimum_psnr": case.get("min_frame_psnr_db", 18.0),
        "mean_psnr": case.get("mean_frame_psnr_db", 20.0),
    }
    _compare(native, reference, tmp_path, case["fps"], limits)
