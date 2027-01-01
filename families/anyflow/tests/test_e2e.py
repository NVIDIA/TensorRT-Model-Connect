# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence

_FAMILY = "anyflow"
_UNMATCHED = "__anyflow_unmatched_testcase__"
_CASES = {}
for path in sorted((Path(__file__).parent / "manifests").glob("*.json")):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for case in manifest["testcases"]:
        if case["name"] in _CASES:
            raise ValueError(f"Duplicate AnyFlow testcase: {case['name']}")
        _CASES[case["name"]] = (manifest, case)


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return

    def names(option):
        return {
            value.strip()
            for group in metafunc.config.getoption(option) or []
            for value in group.split(",")
            if value.strip()
        }

    models = names("--e2e-model")
    model_file = metafunc.config.getoption("--e2e-models-file")
    if model_file:
        models.update(
            line.strip()
            for line in Path(model_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcases = names("--e2e-testcase")
    selected = [
        name
        for name, (manifest, _) in _CASES.items()
        if (not models or models.intersection((_FAMILY, manifest["name"], name)))
        and (not testcases or name in testcases)
    ]
    owned_models = {_FAMILY, *_CASES, *(manifest["name"] for manifest, _ in _CASES.values())}
    if (models.intersection(owned_models) or testcases.intersection(_CASES)) and not selected:
        raise pytest.UsageError("Explicit AnyFlow selection matched no cases")
    if testcases and not models and not selected:
        selected = [_UNMATCHED]
    params = [
        pytest.param(
            name,
            id=name,
            marks=()
            if models or testcases
            else pytest.mark.skip(reason="Select an AnyFlow E2E case"),
        )
        for name in selected
    ]
    metafunc.parametrize("case_name", params)


def _required_path(name: str) -> Path:
    value = os.environ.get(name)
    assert value and Path(value).exists(), f"Selected AnyFlow E2E requires {name}"
    return Path(value)


def _source(path, height, width, fps):
    from PIL import Image, ImageDraw

    images = []
    for i in range(5):
        frame = Image.new("RGB", (width, height), "#e8ca9b")
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, width, height // 3), fill="#eeeae0")
        draw.line((0, height // 3, width, height // 3), fill="#b89461", width=3)
        for row in (5, 6, 7):
            y = row * height // 8
            draw.line((0, y, width, y + 6), fill="#d4ab76", width=2)
        x = width // 3 + i * width // 55
        y = 3 * height // 5
        radius = height // 10
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="#c52329")
        draw.ellipse((x - radius // 2, y - radius // 2, x, y), fill="#f78178")
        images.append(frame)
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0
    )


def _reference(checkpoint, manifest, case, prompt_file, source, initial_latents=None):
    import numpy as np
    import torch
    from diffusers import AnyFlowPipeline, AutoencoderKLWan
    from PIL import Image, ImageSequence
    from transformers import UMT5EncoderModel

    old_matmul = torch.get_float32_matmul_precision()
    old_tf32 = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        vae = AutoencoderKLWan.from_pretrained(
            checkpoint / "vae", torch_dtype=torch.float32, local_files_only=True
        )
        # This checkpoint stores only shared.weight. Transformers 5 uses
        # separate embedding objects unless the serialized weight is tied.
        text_encoder, loading = UMT5EncoderModel.from_pretrained(
            checkpoint / "text_encoder",
            torch_dtype=torch.bfloat16,
            tie_word_embeddings=True,
            local_files_only=True,
            output_loading_info=True,
        )
        assert not loading["missing_keys"], loading["missing_keys"]
        assert text_encoder.encoder.get_input_embeddings().weight is text_encoder.shared.weight
        pipeline = AnyFlowPipeline.from_pretrained(
            checkpoint,
            vae=vae,
            text_encoder=text_encoder,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to("cuda")
        pipeline.set_progress_bar_config(disable=True)
        video = None
        if source is not None:
            with Image.open(source) as handle:
                video = [frame.convert("RGB") for frame in ImageSequence.Iterator(handle)]
        frames = pipeline(
            prompt=prompt_file.read_text(encoding="utf-8"),
            height=manifest["image_height"],
            width=manifest["image_width"],
            num_frames=manifest["video_num_frames"],
            num_inference_steps=case["num_steps"],
            generator=torch.Generator("cpu").manual_seed(case["seed"]),
            guidance_scale=1.0,
            video=video,
            latents=initial_latents,
            output_type="np",
        ).frames[0]
        return np.asarray(frames)
    finally:
        torch.set_float32_matmul_precision(old_matmul)
        torch.backends.cudnn.allow_tf32 = old_tf32


def _save_video(frames, path, fps):
    import numpy as np
    from PIL import Image

    pixels = np.rint(np.clip(frames, 0.0, 1.0) * 255.0).astype(np.uint8)
    images = [Image.fromarray(frame) for frame in pixels]
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0
    )


def _check_supplied_latents(command, checkpoint, manifest, case, prompt_file, tmp_path, seeded):
    import numpy as np
    import torch

    frames, height, width, _ = seeded.shape
    layout = (1, 16, (frames - 1) // 4 + 1, height // 8, width // 8)
    noise = torch.randn(layout, generator=torch.Generator("cpu").manual_seed(case["seed"] + 1))
    packed = noise.permute(0, 2, 1, 3, 4).contiguous().numpy()
    supplied = tmp_path / "initial-latents.f32"
    packed.tofile(supplied)
    record_evidence("inputs", {"prompt_file": prompt_file, "initial_latents": supplied})
    native_raw = tmp_path / "supplied-native.f32"
    command = [*command]
    command[8] = str(native_raw)

    rejected_file = tmp_path / "rejected-latents.f32"
    np.zeros(1, dtype=np.float32).tofile(rejected_file)
    rejected = subprocess.run(
        [*command, str(rejected_file)], capture_output=True, text=True, timeout=120
    )
    assert rejected.returncode != 0 and "initial latent count" in rejected.stderr
    for invalid in (np.nan, np.inf, -np.inf, np.float32(3.4e38)):
        bad = packed.copy()
        bad.flat[0] = invalid
        bad.tofile(rejected_file)
        rejected = subprocess.run(
            [*command, str(rejected_file)], capture_output=True, text=True, timeout=120
        )
        assert rejected.returncode != 0 and "within BF16 range" in rejected.stderr

    subprocess.run([*command, str(supplied)], check=True, timeout=3600)
    native = np.fromfile(native_raw, dtype=np.float32).reshape(seeded.shape)
    reference = _reference(checkpoint, manifest, case, prompt_file, None, noise)
    assert reference.shape == native.shape
    assert np.isfinite(native).all() and np.isfinite(reference).all()

    native_clip = tmp_path / "supplied-native.gif"
    reference_clip = tmp_path / "supplied-reference.gif"
    _save_video(native, native_clip, case["fps"])
    _save_video(reference, reference_clip, case["fps"])
    record_evidence("native", {"supplied_latents_video": native_clip})
    record_evidence("reference", {"supplied_latents_video": reference_clip})

    def minimum_psnr(candidate):
        mse = np.mean((candidate.astype(np.float64) - reference) ** 2, axis=(1, 2, 3))
        return float(np.min(-10 * np.log10(np.maximum(mse, 1e-12))))

    # Evaluate the original seeded run as the ignored-input negative control
    # over the same 17 output frames as the supplied-latent reference.
    threshold = 24.0
    healthy, ignored = minimum_psnr(native), minimum_psnr(seeded)
    record_evidence(
        "reference_comparison",
        {
            "label": "Video from the supplied initial latents",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_clip,
            "reference": reference_clip,
            "checks": [
                {
                    "name": "supplied_min_frame_psnr",
                    "scope": "independent_reference",
                    "actual": healthy,
                    "operator": ">=",
                    "expected": threshold,
                    "passed": healthy >= threshold,
                },
                {
                    "name": "ignored_latents_control_min_frame_psnr",
                    "scope": "independent_reference",
                    "actual": ignored,
                    "operator": "<=",
                    "expected": threshold,
                    "passed": ignored <= threshold,
                },
            ],
        },
    )
    assert healthy >= threshold and ignored <= threshold, (healthy, ignored)


@pytest.mark.e2e
def test_e2e(case_name, tmp_path, request):
    if case_name == _UNMATCHED:
        selected_cases = set()
        for item in request.session.items:
            if item.get_closest_marker("e2e") is None:
                continue
            params = getattr(getattr(item, "callspec", None), "params", {})
            for key in ("case_name", "case"):
                value = params.get(key)
                if isinstance(value, dict):
                    value = value.get("name")
                if isinstance(value, str) and not value.startswith("__"):
                    selected_cases.add(value)
        requested = {
            value.strip()
            for group in request.config.getoption("--e2e-testcase") or []
            for value in group.split(",")
            if value.strip()
        }
        if not requested.intersection(selected_cases):
            pytest.fail("The requested E2E testcase was not collected")
        pytest.skip("The requested E2E testcase belongs to another family")

    import numpy as np
    from huggingface_hub import snapshot_download

    from tensorrt_model_connect.build import BuildRequest, build

    from families.anyflow.tests.prompt_parity import verify_prompt_parity

    manifest, case = _CASES[case_name]
    assert manifest["trust_remote_code"] is False
    runtime_root = _required_path("TRTMC_RUNTIME_ROOT")
    runner = _required_path("TRTMC_NATIVE_BUILD_DIR") / "test_anyflow_sdk_cpp"
    assert runner.is_file(), "The AnyFlow C++ SDK consumer must be built"
    checkpoint = Path(
        snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )
    verify_prompt_parity(runner.with_name("test_anyflow_prompt_parity"), checkpoint, tmp_path)
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(case["prompt"], encoding="utf-8")
    height, width, frames = (
        manifest[key] for key in ("image_height", "image_width", "video_num_frames")
    )
    source = None
    input_evidence = {"prompt_file": prompt_file, "prompt": case["prompt"], "seed": case["seed"]}
    if manifest["task"] == "video_text_to_video_edit":
        source = tmp_path / "source.gif"
        _source(source, height, width, case["fps"])
        input_evidence["video"] = source
    record_evidence("inputs", input_evidence)

    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                family=_FAMILY,
                task=manifest["task"],
                model_dir=checkpoint,
                output_path=bundle,
                precision=manifest["precision"],
                quantization=manifest.get("quantization", "none"),
                tensor_parallel_size=manifest["tensor_parallel_size"],
                image_height=height,
                image_width=width,
                video_num_frames=frames,
            )
        )
    output = tmp_path / "native.f32"
    with evidence_stage("native"):
        command = [
            str(runner),
            str(bundle),
            str(runtime_root),
            str(prompt_file),
            str(source) if source else "-",
            str(case["seed"]),
            str(case["num_steps"]),
            str(case["fps"]),
            str(output),
            str(width),
            str(height),
            str(frames),
        ]
        subprocess.run(command, check=True, timeout=3600)
    native = np.fromfile(output, dtype=np.float32).reshape(frames, height, width, 3)
    with evidence_stage("reference"):
        reference = _reference(checkpoint, manifest, case, prompt_file, source)
    assert reference.shape == native.shape
    assert np.isfinite(native).all() and np.isfinite(reference).all()
    assert 0.0 <= native.min() <= native.max() <= 1.0
    native_clip, reference_clip = tmp_path / "native.gif", tmp_path / "reference.gif"
    _save_video(native, native_clip, case["fps"])
    _save_video(reference, reference_clip, case["fps"])
    record_evidence("native", {"video": native_clip})
    record_evidence("reference", {"video": reference_clip})

    delta = native.astype(np.float64) - reference.astype(np.float64)
    mse = np.mean(delta**2, axis=(1, 2, 3))
    minimum_psnr = float(np.min(-10 * np.log10(np.maximum(mse, 1e-12))))
    # GB300 / TensorRT 11.5, 17 frames per case. Healthy prefix/T2V: 50.45/38.17 dB.
    # Substituting source for target time scored 18.64/19.53 dB against the
    # retained RGB reference. Omitting the flow update scored 9.14/6.59 dB.
    minimum_required = 24.0
    record_evidence(
        "reference_comparison",
        {
            "label": "Video against the Diffusers AnyFlow pipeline",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_clip,
            "reference": reference_clip,
            "checks": [
                {
                    "name": "min_frame_psnr",
                    "label": "Minimum frame PSNR (dB)",
                    "scope": "independent_reference",
                    "actual": minimum_psnr,
                    "operator": ">=",
                    "expected": minimum_required,
                    "passed": minimum_psnr >= minimum_required,
                },
            ],
        },
    )
    assert minimum_psnr >= minimum_required, f"Minimum frame PSNR {minimum_psnr:.2f} dB"
    if source is None:
        _check_supplied_latents(command, checkpoint, manifest, case, prompt_file, tmp_path, native)
