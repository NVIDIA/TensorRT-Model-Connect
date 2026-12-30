# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the pinned checkpoint and compare the public C++ Task with Diffusers."""

import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect.build import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

from .official_reference import generate


MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
assert len(CASES) == sum(len(manifest["testcases"]) for manifest in MANIFESTS)


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = set()
    for raw in config.getoption("--e2e-model") or []:
        models.update(part.strip() for part in raw.split(",") if part.strip())
    if path := config.getoption("--e2e-models-file"):
        models.update(
            value
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if (value := line.strip()) and not value.startswith("#")
        )
    cases = {
        part.strip()
        for raw in config.getoption("--e2e-testcase") or []
        for part in raw.split(",")
        if part.strip()
    }
    active = models or cases
    family_root = Path(__file__).resolve().parents[1]
    family_only = bool(config.args) and all(
        Path(argument.split("::", 1)[0]).resolve().is_relative_to(family_root)
        for argument in config.args
    )
    names = {MANIFESTS[0]["family"], *CASES}
    names.update(manifest["name"] for manifest in MANIFESTS)
    family_selected = bool(models.intersection(names))
    if (family_selected or family_only) and cases and not cases.intersection(CASES):
        raise pytest.UsageError("no Helios testcase matches the explicit selection")
    selected = []
    for name, (manifest, _) in CASES.items():
        chosen = bool(models.intersection({manifest["name"], manifest["family"], name}))
        if (not models or chosen) and (not cases or name in cases):
            selected.append(name)
    if active:
        return metafunc.parametrize("case_name", selected)
    marks = [pytest.mark.skip(reason="requires explicit E2E selection")]
    metafunc.parametrize("case_name", [pytest.param(name, marks=marks) for name in selected])


def save_animation(frames, path):
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=[40, 40, 50] * 11, loop=0
    )


def video_psnr(actual, expected):
    error = np.mean(np.square(actual.astype(np.float64) - expected))
    return float(-10.0 * np.log10(max(error, 1e-12)))


def source_frames(path, width, height):
    from PIL import Image, ImageDraw, ImageSequence

    frames = []
    for i in range(33):
        image = Image.new("RGB", (width, height), "#81bde9")
        draw = ImageDraw.Draw(image)
        road = 5 * height // 8
        draw.ellipse((-width // 6, height // 4, width, road + height // 6), fill="#75a353")
        draw.rectangle((0, road, width, height), fill="#83a866")
        draw.rectangle((0, road, width, road + height // 5), fill="#3b3c43")
        for x in range(0, width, width // 8):
            draw.rectangle(
                (x, road + height // 10, x + width // 16, road + height // 10 + 2), fill="#e2cf94"
            )
        x, y = width // 16 + i * width // 96, road - height // 20
        w, h = width // 6, height // 9
        draw.polygon(
            [
                (x + w // 5, y + h // 2),
                (x + w // 3, y),
                (x + 3 * w // 4, y),
                (x + 9 * w // 10, y + h // 2),
            ],
            fill="#a72323",
        )
        draw.rounded_rectangle((x, y + h // 3, x + w, y + h), radius=5, fill="#da2929")
        for cx in (x + w // 5, x + 4 * w // 5):
            r = h // 5
            draw.ellipse((cx - r, y + h - r, cx + r, y + h + r), fill="#15171b")
        frames.append(image)
    save_animation(frames, path)
    with Image.open(path) as opened:
        return [frame.convert("RGB") for frame in ImageSequence.Iterator(opened)]


@pytest.mark.gpu
def test_e2e(case_name, tmp_path):
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image

    manifest, case = CASES[case_name]
    assert torch.cuda.is_available(), "Helios E2E requires CUDA"
    checkpoint = Path(
        snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    bundle = tmp_path / manifest["bundle"]
    width, height = manifest["image_width"], manifest["image_height"]
    source_path = tmp_path / "source.gif"
    frames = source_frames(source_path, width, height)
    assert len(frames) == manifest["video_num_frames"]
    pixels = tmp_path / "source.rgb"
    history = np.asarray([np.asarray(frame) for frame in frames], dtype=np.uint8)
    history.tofile(pixels)
    record_evidence(
        "checkpoint", {"repo_id": manifest["hf_id"], "revision": manifest["hf_revision"]}
    )
    record_evidence(
        "inputs",
        {
            "video": source_path,
            "prompt": case["prompt"],
            "seed": case["seed"],
            "steps": case["num_steps"],
            "guidance": case["guidance_scale"],
        },
    )
    with evidence_stage("build"):
        subprocess.run(
            ["cmake", "--build", str(native_build), "--target", "test_helios_sdk_cpp"], check=True
        )
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=bundle,
                family=manifest["family"],
                task=manifest["task"],
                precision=manifest["precision"],
                quantization=manifest.get("quantization"),
                tensor_parallel_size=manifest["tensor_parallel_size"],
                image_width=width,
                image_height=height,
                video_num_frames=manifest["video_num_frames"],
                max_sequence_length=manifest["max_sequence_length"],
            )
        )
    native_raw = tmp_path / "future.f32"
    with evidence_stage("runtime"):
        subprocess.run(
            [
                str(native_build / "test_helios_sdk_cpp"),
                str(bundle),
                str(runtime),
                str(pixels),
                str(width),
                str(height),
                str(case["seed"]),
                str(case["num_steps"]),
                str(case["guidance_scale"]),
                case["prompt"],
                str(native_raw),
            ],
            check=True,
        )
    actual = np.fromfile(native_raw, dtype=np.float32).reshape(33, height, width, 3)
    with evidence_stage("reference"):
        expected = generate(checkpoint, frames, case, manifest["max_sequence_length"])
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    native_path, reference_path = tmp_path / "native.gif", tmp_path / "reference.gif"
    for video, path in [(actual, native_path), (expected, reference_path)]:
        images = [
            Image.fromarray(np.clip(np.rint(frame * 255), 0, 255).astype(np.uint8))
            for frame in video
        ]
        save_animation(images, path)
    record_evidence("native", {"video": native_path})
    record_evidence("reference", {"video": reference_path})
    psnr = video_psnr(actual, expected)
    # A B300 TensorRT 11.5 calibration gave 34.81 dB for one healthy run.
    # The four incorrect continuations scored 19.07–20.00 dB on the retained media.
    # The FP8 case (28 dB) gave 31.7 dB on B200 and 32.2 dB on B300; scaling its
    # activation scales by 0.3 dropped it to 19.0-19.2 dB.
    limit = case["minimum_psnr_db"]
    control_limit = math.nextafter(float(limit), -math.inf)
    controls = {
        "input replay": video_psnr(history / 255.0, expected),
        "frozen last history frame": video_psnr(history[-1] / 255.0, expected),
        "reversed future": video_psnr(expected[::-1], expected),
        "mirrored future": video_psnr(expected[:, :, ::-1], expected),
    }
    record_evidence(
        "reference_comparison",
        {
            "label": "Future frame parity",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": "psnr",
                    "label": "Video PSNR (dB)",
                    "scope": "independent_reference",
                    "actual": float(psnr),
                    "operator": ">=",
                    "expected": limit,
                    "passed": bool(psnr >= limit),
                },
                *[
                    {
                        "name": name.replace(" ", "_"),
                        "label": f"Negative control: {name} PSNR (dB)",
                        "scope": "independent_reference",
                        "actual": value,
                        "operator": "<=",
                        "expected": control_limit,
                        "passed": value <= control_limit,
                    }
                    for name, value in controls.items()
                ],
            ],
        },
    )
    assert psnr >= limit, f"Video PSNR {psnr:.2f} dB is below {limit} dB"
    assert max(controls.values()) < limit, f"Threshold permits a wrong continuation: {controls}"
