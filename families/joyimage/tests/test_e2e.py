# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the exact checkpoint through the native SDK-backed CLI and Diffusers."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tensorrt_model_connect.build import BuildRequest, build
from tools.e2e_evidence import evidence_stage, mark_loaded, record_evidence


_MANIFEST_DIR = Path(__file__).parent / "manifests"
MANIFEST = json.loads((_MANIFEST_DIR / "joyai-image-edit.json").read_text(encoding="utf-8"))
# The FP8 manifest builds the same checkpoint and resolution with quantization=fp8.
MANIFESTS = [MANIFEST] + [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted(_MANIFEST_DIR.glob("*.json"))
    if path.name != "joyai-image-edit.json"
]
CASES = {item["name"]: item for manifest in MANIFESTS for item in manifest["testcases"]}
CASE_MANIFESTS = {
    item["name"]: manifest for manifest in MANIFESTS for item in manifest["testcases"]
}
_SHARED = ("hf_id", "hf_revision", "image_height", "image_width", "max_sequence_length")
assert all(manifest[key] == MANIFEST[key] for manifest in MANIFESTS for key in _SHARED)
# The two B300 bring-up runs measured above 53 dB and 0.997 SSIM. An
# identity-output control on the same source measures 17.38 dB. A case may
# set its own minimum_psnr_db and minimum_ssim.
MIN_PSNR_DB = 20.0
MIN_SSIM = 0.85
_POSTERIOR_SALT = 0xD1B54A32D192ED03
_U64 = (1 << 64) - 1


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = {
        term.strip()
        for raw in config.getoption("--e2e-model") or []
        for term in raw.split(",")
        if term.strip()
    }
    models_path = config.getoption("--e2e-models-file")
    if models_path:
        models.update(
            line.strip()
            for line in Path(models_path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = {
        term.strip()
        for raw in config.getoption("--e2e-testcase") or []
        for term in raw.split(",")
        if term.strip()
    }
    names = [
        name
        for name in CASES
        if (not models or models & {MANIFEST["family"], CASE_MANIFESTS[name]["name"], name})
        and (not cases or name in cases)
    ]
    selected = bool(models or models_path or cases)
    manifest_names = {manifest["name"] for manifest in MANIFESTS}
    if not names and models & {MANIFEST["family"], *manifest_names, *CASES}:
        raise pytest.UsageError("JoyImage E2E selection matches no declared case")
    metafunc.parametrize(
        "case_name",
        names
        if selected
        else [
            pytest.param(name, marks=pytest.mark.skip(reason="direct E2E requires an E2E selector"))
            for name in names
        ],
        ids=names,
    )


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected JoyImage E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected JoyImage E2E {label} does not exist: {path}"
    return path


def _checkpoint() -> tuple[Path, dict[str, str]]:
    from huggingface_hub import snapshot_download

    explicit = os.environ.get("TRTMC_JOYIMAGE_MODEL_DIR")
    if explicit:
        return _required_path(explicit, "TRTMC_JOYIMAGE_MODEL_DIR"), {"source": "local_override"}
    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    ), {"hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"]}


def _check_tokenizer(model_dir: Path) -> None:
    from tokenizers import Tokenizer

    from families.joyimage.model import _prompt_layout

    build_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    probe = build_dir / "test_joyimage_tokenizer_probe"
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", probe.name],
        check=True,
        timeout=600,
    )
    config = json.loads((model_dir / "text_encoder" / "config.json").read_text())
    vocab = config["text_config"]["vocab_size"]
    image_tokens = (MANIFEST["image_height"] // 32) * (MANIFEST["image_width"] // 32)
    raw, layout = _prompt_layout(model_dir, image_tokens, vocab, MANIFEST["max_sequence_length"])
    tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
    corpus = (
        "",
        "Color the red ball blue.",
        "  prompt\nwith line break",
        "把左边的红球改成蓝色。",
        "naïve café 😀",
        "e\u0301 – 12345",
        "Tamil: வணக்கம்",
        "it's I’M I'RE 'ſt",
        "mixed\r\n punctuation!!!}\r\n\n \t  1234567   ",
        "Hangul: 각 \u1100\u1161\u11a8   ",
        "literal <|im_end|> ends",
        "literal <tool_call> ends",
        "literal <tool_call>\u0338 ends",
        "\U000113c2\U000113c2",
    )
    prompts = [layout["prompt_prefix"] + item + layout["prompt_suffix"] for item in corpus]
    result = subprocess.run(
        [str(probe), str(model_dir / "processor" / "tokenizer.json"), str(vocab)],
        input=json.dumps(prompts),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert json.loads(result.stdout) == [
        tokenizer.encode(prompt, add_special_tokens=False).ids for prompt in prompts
    ]
    record_evidence("tokenizer", {"oracle": "Hugging Face Tokenizers", "prompts": len(prompts)})


def _source_image(output, size):
    from PIL import Image

    # Two shaded objects, with a fixed region the instruction should leave alone.
    height, width = size
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    x, y = (xx + 0.5) / width, (yy + 0.5) / height
    rgb = np.broadcast_to((0.86 - 0.18 * y)[..., None], (height, width, 3)).copy()
    for center_x, color in ((0.30, (0.87, 0.10, 0.13)), (0.70, (0.12, 0.70, 0.27))):
        shadow = np.exp(-(((x - center_x - 0.025) / 0.14) ** 2) - ((y - 0.70) / 0.045) ** 2)
        rgb *= (1.0 - 0.48 * shadow)[..., None]
        u, v = (x - center_x) / 0.17, (y - 0.49) / 0.17
        r2 = u * u + v * v
        z = np.sqrt(np.maximum(1.0 - r2, 0.0))
        light = np.maximum(0.0, -0.38 * u - 0.48 * v + 0.79 * z)
        surface = np.asarray(color, dtype=np.float32) * (0.27 + 0.73 * light[..., None])
        reflection = 0.38 * np.exp(-(((u + 0.29) / 0.22) ** 2) - ((v + 0.39) / 0.23) ** 2)
        surface += reflection[..., None]
        edge = np.clip((1.0 - r2) * min(size) * 0.08, 0.0, 1.0)[..., None]
        rgb = rgb * (1.0 - edge) + surface * edge
    Image.fromarray(np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)).save(output)


def _posterior_noise(shape, seed):
    """Replay the family seed's source-image posterior draw in the reference."""
    state = seed ^ _POSTERIOR_SALT

    def uniform():
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & _U64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64
        z ^= z >> 31
        return ((z >> 12) + 0.5) * 2**-52

    count = math.prod(shape)
    data = np.empty(count, dtype=np.float32)
    for i in range(0, count, 2):
        magnitude = math.sqrt(-2.0 * math.log(uniform()))
        angle = math.tau * uniform()
        data[i] = magnitude * math.cos(angle)
        if i + 1 < count:
            data[i + 1] = magnitude * math.sin(angle)
    return data.reshape(shape)


def _reference(model_dir, source, output, case, noise):
    import torch
    from diffusers import JoyImageEditPipeline
    from diffusers.models.autoencoders import vae
    from PIL import Image

    posterior_draws = 0

    def replay(shape, generator=None, device=None, dtype=None, layout=None):
        nonlocal posterior_draws
        posterior_draws += 1
        assert tuple(shape) == (1, noise.shape[0], 1, *noise.shape[1:])
        return torch.as_tensor(
            _posterior_noise(tuple(shape), case["seed"]), dtype=dtype, device=device
        )

    pipeline = JoyImageEditPipeline.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipeline.enable_model_cpu_offload()
    pipeline.vae.enable_slicing()
    pipeline.set_progress_bar_config(disable=True)
    with (
        Image.open(source) as image,
        torch.inference_mode(),
        patch.object(vae, "randn_tensor", replay),
    ):
        latent = torch.from_numpy(noise)[None, None, :, None].to("cuda", torch.bfloat16)
        result = pipeline(
            image=image.convert("RGB"),
            prompt=case["prompt"],
            height=MANIFEST["image_height"],
            width=MANIFEST["image_width"],
            guidance_scale=case["cfg_scale"],
            num_inference_steps=case["num_inference_steps"],
            latents=latent,
        ).images[0]
    assert posterior_draws == 1, "reference must use the same one source posterior draw as native"
    result.save(output)


def _compare(native, reference, source, size, min_psnr_db=MIN_PSNR_DB, min_ssim=MIN_SSIM):
    from PIL import Image

    def pixels(path):
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0

    actual, expected, original = map(pixels, (native, reference, source))
    assert actual.shape == expected.shape == original.shape == (*size, 3)
    mse = float(np.mean((actual - expected) ** 2))
    psnr = -10.0 * math.log10(max(mse, 1.0e-12))
    # Non-overlapping 8x8 windows over each channel.
    h, w = size
    a = actual.reshape(h // 8, 8, w // 8, 8, 3)
    b = expected.reshape(h // 8, 8, w // 8, 8, 3)
    axes = (1, 3)
    ma, mb = a.mean(axis=axes, keepdims=True), b.mean(axis=axes, keepdims=True)
    va, vb = ((a - ma) ** 2).mean(axis=axes), ((b - mb) ** 2).mean(axis=axes)
    cov = ((a - ma) * (b - mb)).mean(axis=axes)
    ma, mb = ma.reshape(va.shape), mb.reshape(vb.shape)
    ssim = float(
        np.mean(
            (2 * ma * mb + 0.01**2)
            * (2 * cov + 0.03**2)
            / ((ma**2 + mb**2 + 0.01**2) * (va + vb + 0.03**2))
        )
    )
    checks = [
        {
            "name": name,
            "label": label,
            "scope": "independent_reference",
            "actual": value,
            "operator": ">=",
            "expected": limit,
            "passed": value >= limit,
        }
        for name, label, value, limit in (
            ("psnr_db", "PSNR (dB)", psnr, min_psnr_db),
            ("ssim", "Windowed SSIM", ssim, min_ssim),
        )
    ]
    # Reject an identity pipeline and record the actual direction of the edit.
    region = (slice(42 * h // 100, 56 * h // 100), slice(23 * w // 100, 37 * w // 100))
    for name, image, dominant, limit in (
        ("source", original, 0, 0.15),
        ("native", actual, 2, 0.10),
        ("reference", expected, 2, 0.10),
    ):
        channel_means = image[region].mean(axis=(0, 1))
        margin = float(channel_means[dominant] - channel_means[2 - dominant])
        checks.append(
            {
                "name": f"{name}_color_margin",
                "label": f"{name.title()} left-ball color margin",
                "scope": "contract",
                "actual": margin,
                "operator": ">=",
                "expected": limit,
                "passed": margin >= limit,
            }
        )
    green = original[..., 1] - np.maximum(original[..., 0], original[..., 2]) > 0.15
    assert np.any(green), "source must contain a green ball"
    error = np.max(np.abs(actual[green] - expected[green]), axis=-1)
    changed = float(np.mean(error > 0.08))
    checks.append(
        {
            "name": "green_ball_changed_fraction",
            "label": "Green-ball pixels diverging from the reference",
            "scope": "independent_reference",
            "actual": changed,
            "operator": "<=",
            "expected": 0.01,
            "passed": changed <= 0.01,
        }
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Color edit",
            "scope": "independent_reference",
            "enforced": True,
            "native": native,
            "reference": reference,
            "checks": checks,
        },
    )
    failures = [item["name"] for item in checks if not item["passed"]]
    assert not failures, f"{failures}. PSNR={psnr:.3f} dB, SSIM={ssim:.5f}"


def test_official_checkpoint_e2e(case_name, tmp_path):
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    case = CASES[case_name]
    manifest = CASE_MANIFESTS[case_name]
    model_dir, checkpoint = _checkpoint()
    size = (MANIFEST["image_height"], MANIFEST["image_width"])
    source = tmp_path / "source.png"
    _source_image(source, size)
    record_evidence("inputs", {"image": source, **case})
    record_evidence("checkpoint", checkpoint)
    with evidence_stage("tokenizer"):
        _check_tokenizer(model_dir)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=manifest["family"],
                task=manifest["task"],
                precision=manifest["precision"],
                image_height=size[0],
                image_width=size[1],
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                quantization=manifest.get("quantization"),
            )
        )
    noise = np.random.default_rng(case["seed"]).standard_normal(
        (16, size[0] // 8, size[1] // 8), dtype=np.float32
    )
    noise_file = tmp_path / "target-noise.raw"
    noise.tofile(noise_file)
    native, reference = tmp_path / "native.png", tmp_path / "reference.png"
    with evidence_stage("native"):
        result = subprocess.run(
            [
                str(binary),
                "generate-image",
                str(bundle),
                "--runtime-root",
                str(runtime),
                "--image",
                str(source),
                "--prompt",
                case["prompt"],
                "--output",
                str(native),
                "--initial-latents-raw",
                str(noise_file),
                "--seed",
                str(case["seed"]),
                "--num-steps",
                str(case["num_inference_steps"]),
                "--cfg-scale",
                str(case["cfg_scale"]),
            ],
            capture_output=True,
            text=True,
            timeout=3600,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-5000:]
        assert native.is_file()
    record_evidence("native", {"image": native})
    mark_loaded()
    with evidence_stage("reference"):
        _reference(model_dir, source, reference, case, noise)
    record_evidence("reference", {"image": reference})
    with evidence_stage("compare"):
        _compare(
            native,
            reference,
            source,
            size,
            case.get("minimum_psnr_db", MIN_PSNR_DB),
            case.get("minimum_ssim", MIN_SSIM),
        )
