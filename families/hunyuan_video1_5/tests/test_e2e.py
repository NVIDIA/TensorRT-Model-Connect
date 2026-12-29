# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline real-checkpoint text-to-video generation against the Diffusers pipeline."""

from __future__ import annotations

import gc
import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

_MANIFEST = json.loads(
    (Path(__file__).parent / "manifests/hunyuan-video1.5-480p-t2v.json").read_text(encoding="utf-8")
)
# The FP8 manifest quantizes the denoiser at build time (``quantization`` in the manifest).
_MANIFESTS = (
    _MANIFEST,
    json.loads(
        (Path(__file__).parent / "manifests/hunyuan-video1.5-480p-t2v-fp8.json").read_text(
            encoding="utf-8"
        )
    ),
)
_UNMATCHED_TESTCASES = "__unmatched_e2e_testcases__"


def _selected_options(config) -> tuple[set[str], set[str]]:
    models: set[str] = set()
    for value in config.getoption("--e2e-model"):
        models.update(part.strip() for part in value.split(",") if part.strip())
    listing = config.getoption("--e2e-models-file")
    if listing:
        models.update(
            line.strip()
            for line in Path(listing).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    cases: set[str] = set()
    for value in config.getoption("--e2e-testcase"):
        cases.update(part.strip() for part in value.split(",") if part.strip())
    return models, cases


def _require_collected_testcases(config, items) -> None:
    _, cases = _selected_options(config)
    collected = {
        item.callspec.params["case_name"]
        for item in items
        if item.originalname.startswith("test_")
        and item.originalname.endswith("e2e")
        and hasattr(item, "callspec")
        and "case_name" in item.callspec.params
        and item.callspec.params["case_name"] != _UNMATCHED_TESTCASES
    }
    missing = sorted(cases - collected)
    if missing:
        raise pytest.UsageError("Unmatched --e2e-testcase selector(s): " + ", ".join(missing))
    pytest.skip("selected --e2e-testcase belongs to another family")


def _cases():
    return [(manifest, case) for manifest in _MANIFESTS for case in manifest["testcases"]]


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = _selected_options(metafunc.config)
    selected = bool(models or cases)

    params = []
    for manifest, case in _cases():
        name = case["name"]
        if models and not models.intersection({manifest["name"], manifest["family"], name}):
            continue
        if cases and name not in cases:
            continue
        marks = [pytest.mark.gpu, pytest.mark.trt]
        if not selected:
            marks.append(pytest.mark.skip(reason="select a HunyuanVideo 1.5 E2E case"))
        params.append(pytest.param(name, id=name, marks=marks))
    known = {_MANIFEST["family"]}
    for manifest, case in _cases():
        known |= {manifest["name"], case["name"]}
    if models.intersection(known) and not params:
        raise pytest.UsageError("HunyuanVideo 1.5 model and testcase selectors match no case")
    if cases and not models and not params:
        params.append(pytest.param(_UNMATCHED_TESTCASES, id=_UNMATCHED_TESTCASES))
    metafunc.parametrize("case_name", params)


@pytest.fixture(scope="module")
def checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=_MANIFEST["hf_id"], revision=_MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def native_helpers():
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    targets = [
        "test_hunyuan_video1_5_sdk_cpp",
        "test_hunyuan_video1_5_sdk_c",
        "test_hunyuan_video1_5_tokenizer",
    ]
    subprocess.run(
        ["cmake", "--build", native_build, "--target", *targets], check=True, timeout=1800
    )
    return native_build


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("hunyuan_video1_5_bundle")


def check_tokenizers(checkpoint: Path, binary: Path, tmp_path: Path, reference, case_prompt: str):
    from diffusers.pipelines.hunyuan_video1_5.pipeline_hunyuan_video1_5 import (
        extract_glyph_texts,
        format_text_input,
    )

    from families.hunyuan_video1_5.model import _tokenizer

    prompts = [
        case_prompt,
        "",
        "A Café and a Cafe\u0301",
        "## Hunyuan ### tags #### punctuation",
        'He said "Hello" and “你好” and "Hello".\n\tNumbers 2026 and 123.',
        "She's here. They'RE not! <|im_end|>\n",
        'Line1 "a\nb" "ok"',
        'A sign that reads "<extra_id_9>".',
        " ".join(["test"] * 1050),
        'A note saying "' + ("你好" * 120) + '".',
    ]
    asset = tmp_path / "tokenizer.json"
    asset.write_bytes(_tokenizer(checkpoint, 152064, 1510))
    response = subprocess.run(
        [binary, asset],
        input=json.dumps(prompts),
        text=True,
        capture_output=True,
        check=True,
        timeout=90,
    )
    results = json.loads(response.stdout)
    for prompt_text, actual in zip(prompts, results, strict=True):
        formatted = format_text_input([prompt_text], reference.system_message)
        expected = reference.tokenizer.apply_chat_template(
            formatted,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            padding="max_length",
            max_length=1108,
            truncation=True,
        )
        assert actual["text_ids"] == expected["input_ids"][0]
        assert actual["text_mask"] == expected["attention_mask"][0][108:]
        glyph = extract_glyph_texts(prompt_text)
        if glyph is None:
            assert not actual["glyph_ids"]
            assert actual["glyph_mask"] == [0] * 256
            continue
        expected_glyph = reference.tokenizer_2(
            glyph, max_length=256, padding="max_length", truncation=True, add_special_tokens=True
        )
        assert actual["glyph_ids"] == expected_glyph["input_ids"]
        assert actual["glyph_mask"] == expected_glyph["attention_mask"]


def _check_guidance(bundle_path: Path, reference_scale: float) -> int:
    with bundle_path.open("rb") as stream:
        assert stream.read(8) == b"BUNDLE\x01\x00"
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))
        section = header["sections"]["runtime.json"]
        stream.seek(16 + size + section["offset"])
        runtime = json.loads(stream.read(section["length"]))
    native_scale = float(runtime["guider"]["scale"])
    record_evidence(
        "guidance", {"native": {"scale": native_scale}, "reference": {"scale": reference_scale}}
    )
    matched = int(native_scale == reference_scale)
    assert matched == 1
    return matched


_EXPECTED_MODEL_INDEX = {
    "_class_name": "HunyuanVideo15Pipeline",
    "guider": ["diffusers", "ClassifierFreeGuidance"],
    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    "text_encoder": ["transformers", "Qwen2_5_VLTextModel"],
    "text_encoder_2": ["transformers", "T5EncoderModel"],
    "tokenizer": ["transformers", "Qwen2TokenizerFast"],
    "tokenizer_2": ["transformers", "ByT5Tokenizer"],
    "transformer": ["diffusers", "HunyuanVideo15Transformer3DModel"],
    "vae": ["diffusers", "AutoencoderKLHunyuanVideo15"],
}


def _validate_reference_index(checkpoint: Path) -> None:
    from families.hunyuan_video1_5.weights import read_json

    index = read_json(checkpoint / "model_index.json")
    for key, expected in _EXPECTED_MODEL_INDEX.items():
        if index.get(key) != expected:
            raise ValueError(f"Unexpected reference model_index.json entry for {key!r}")
    for subdir in ("text_encoder", "text_encoder_2", "transformer", "vae"):
        comp_dir = checkpoint / subdir
        for shard_index in sorted(comp_dir.glob("*.index.json")):
            weight_map = read_json(shard_index).get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Invalid shard weight_map in {shard_index}")
            for shard in set(weight_map.values()):
                if (
                    not isinstance(shard, str)
                    or not shard.endswith(".safetensors")
                    or "/" in shard
                    or "\\" in shard
                    or shard in (".", "..")
                    or not (comp_dir / shard).is_file()
                ):
                    raise ValueError(f"Unsafe shard path {shard!r} in {shard_index}")


def reference_video(
    checkpoint: Path,
    case: dict,
    prompt_file: Path,
    latent_file: Path,
    helpers: Path,
    tmp_path: Path,
    num_frames: int,
    height: int,
    width: int,
):
    import torch
    from diffusers import HunyuanVideo15Pipeline
    from transformers import Qwen2_5_VLTextModel, T5EncoderModel

    _validate_reference_index(checkpoint)
    precision = {"bf16": torch.bfloat16}[case["reference_precision"]]
    text_encoder = Qwen2_5_VLTextModel.from_pretrained(
        checkpoint / "text_encoder",
        torch_dtype=precision,
        attn_implementation="sdpa",
        use_safetensors=True,
        local_files_only=True,
    )
    text_encoder_2 = T5EncoderModel.from_pretrained(
        checkpoint / "text_encoder_2",
        torch_dtype=torch.float32,
        attn_implementation="eager",
        use_safetensors=True,
        local_files_only=True,
    )
    pipe = HunyuanVideo15Pipeline.from_pretrained(
        checkpoint,
        torch_dtype=precision,
        text_encoder=text_encoder,
        text_encoder_2=text_encoder_2,
        use_safetensors=True,
        local_files_only=True,
    )
    ref_guidance_scale = float(pipe.guider.guidance_scale)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    prompt = prompt_file.read_text(encoding="utf-8")
    check_tokenizers(
        checkpoint, helpers / "test_hunyuan_video1_5_tokenizer", tmp_path, pipe, prompt
    )
    latent_frames = (num_frames - 1) // 4 + 1
    noise = np.fromfile(latent_file, dtype=np.float32).reshape(
        1, 32, latent_frames, height // 16, width // 16
    )
    latents = torch.from_numpy(noise).to(device="cuda", dtype=precision)
    pipe.guider = pipe.guider.new(guidance_scale=float(case["guidance_scale"]))
    with torch.inference_mode():
        actual = pipe(
            prompt=prompt,
            negative_prompt=case.get("negative_prompt", ""),
            height=height,
            width=width,
            num_frames=num_frames,
            latents=latents,
            num_inference_steps=int(case["num_inference_steps"]),
            output_type="np",
        ).frames[0]
    del pipe, latents
    gc.collect()
    torch.cuda.empty_cache()
    return np.asarray(actual, dtype=np.float32), ref_guidance_scale


def _native_sdk(
    case: dict,
    prompt_file: Path,
    latent_file: Path,
    bundle_path: Path,
    helpers: Path,
    tmp_path: Path,
    num_frames: int,
    height: int,
    width: int,
) -> np.ndarray:
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    output_name = "native.f32"
    output = tmp_path / output_name
    argv = [
        helpers / f"test_hunyuan_video1_5_sdk_{case['consumer']}",
        bundle_path,
        runtime,
        prompt_file,
        latent_file,
        str(case["num_inference_steps"]),
        str(case["fps"]),
        output_name,
        str(case["guidance_scale"]),
        case.get("negative_prompt", ""),
    ]
    record_evidence("commands", {"argv": [str(arg) for arg in argv]})
    completed = subprocess.run(
        argv, cwd=tmp_path, text=True, capture_output=True, check=True, timeout=1800
    )
    shape = json.loads(completed.stdout.strip().splitlines()[-1])
    assert shape == {
        "task": "text_to_video",
        "frames": num_frames,
        "height": height,
        "width": width,
        "channels": 3,
    }
    return np.fromfile(output, dtype=np.float32).reshape(num_frames, height, width, 3)


def _native_cli(
    case: dict,
    latent_file: Path,
    bundle_path: Path,
    tmp_path: Path,
    num_frames: int,
    height: int,
    width: int,
) -> np.ndarray:
    from PIL import Image

    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    out_dir = tmp_path / "cli_frames"
    argv = [
        binary,
        "generate-video",
        bundle_path,
        "--runtime-root",
        runtime,
        "--prompt",
        case["prompt"],
        "--num-steps",
        str(case["num_inference_steps"]),
        "--guidance-scale",
        str(case["guidance_scale"]),
        "--initial-latents-raw",
        latent_file,
        "--output",
        out_dir,
    ]
    negative_prompt = case.get("negative_prompt", "")
    if negative_prompt:
        argv.extend(["--negative-prompt", negative_prompt])
    completed = subprocess.run(argv, text=True, capture_output=True, check=True, timeout=1800)
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["height"] == height and payload["width"] == width
    assert len(payload["frames"]) == num_frames
    frames = [np.asarray(Image.open(path), dtype=np.uint8) for path in payload["frames"]]
    return np.stack(frames, axis=0)


def _quantize(frames: np.ndarray) -> np.ndarray:
    assert np.isfinite(frames).all() and frames.min() >= 0.0 and frames.max() <= 1.0
    return np.rint(frames * 255.0).astype(np.uint8)


def _save_gif(frames_u8: np.ndarray, fps: float, path: Path) -> Path:
    from PIL import Image

    pil_frames = [Image.fromarray(frame) for frame in frames_u8]
    pil_frames[0].save(
        path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=max(1, round(1000.0 / fps)),
        loop=0,
    )
    return path


def _psnr(actual_u8: np.ndarray, expected_u8: np.ndarray) -> float:
    diff = (actual_u8.astype(np.float64) - expected_u8.astype(np.float64)) / 255.0
    mse = float(np.mean(diff * diff))
    return float(-10.0 * np.log10(max(mse, 1e-12)))


def test_e2e(case_name, tmp_path, request, monkeypatch):
    if case_name == _UNMATCHED_TESTCASES:
        _require_collected_testcases(request.config, request.session.items)
    else:
        _, cases = _selected_options(request.config)
        if cases:
            collected = {
                item.callspec.params["case_name"]
                for item in request.session.items
                if item.originalname.startswith("test_")
                and item.originalname.endswith("e2e")
                and hasattr(item, "callspec")
                and "case_name" in item.callspec.params
                and item.callspec.params["case_name"] != _UNMATCHED_TESTCASES
            }
            missing = sorted(cases - collected)
            if missing:
                raise pytest.UsageError(
                    "Unmatched --e2e-testcase selector(s): " + ", ".join(missing)
                )

    checkpoint = request.getfixturevalue("checkpoint")
    native_helpers = request.getfixturevalue("native_helpers")
    bundle_dir = request.getfixturevalue("bundle_dir")

    from PIL import Image
    import torch

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)

    manifest, case = next((m, c) for m, c in _cases() if c["name"] == case_name)
    bundle = bundle_dir / manifest["bundle"]
    height = int(manifest["image_height"])
    width = int(manifest["image_width"])
    num_frames = int(manifest["video_num_frames"])
    latent_frames = (num_frames - 1) // 4 + 1
    fps = float(case["fps"])

    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(case["prompt"], encoding="utf-8")
    latent_file = tmp_path / "initial.f32"
    rng = np.random.default_rng(int(case["seed"]))
    rng.standard_normal((1, 32, latent_frames, height // 16, width // 16), dtype=np.float32).tofile(
        latent_file
    )

    record_evidence(
        "inputs",
        {
            "prompt": case["prompt"],
            "negative_prompt": case.get("negative_prompt", ""),
            "prompt_file": prompt_file,
            "initial_latents": latent_file,
            "seed": int(case["seed"]),
            "num_steps": int(case["num_inference_steps"]),
            "guidance_scale": float(case["guidance_scale"]),
            "num_frames": num_frames,
            "fps": fps,
            "height": height,
            "width": width,
        },
    )

    with evidence_stage("reference"):
        reference, ref_guidance = reference_video(
            checkpoint,
            case,
            prompt_file,
            latent_file,
            native_helpers,
            tmp_path,
            num_frames,
            height,
            width,
        )

    with evidence_stage("build"):
        if not bundle.is_file():
            build(
                BuildRequest(
                    checkpoint,
                    bundle,
                    manifest["family"],
                    manifest["task"],
                    manifest["precision"],
                    image_height=height,
                    image_width=width,
                    video_num_frames=num_frames,
                    max_sequence_length=int(manifest["max_sequence_length"]),
                    tensor_parallel_size=int(manifest["tensor_parallel_size"]),
                    quantization=manifest.get("quantization"),
                )
            )
        guidance_agreements = _check_guidance(bundle, ref_guidance)

    with evidence_stage("native"):
        native = _native_sdk(
            case,
            prompt_file,
            latent_file,
            bundle,
            native_helpers,
            tmp_path,
            num_frames,
            height,
            width,
        )

    native_u8 = _quantize(native)
    reference_u8 = _quantize(reference)
    assert native_u8.shape == reference_u8.shape == (num_frames, height, width, 3)

    if case["consumer"] == "cpp":
        cli_u8 = _native_cli(case, latent_file, bundle, tmp_path, num_frames, height, width)
        assert cli_u8.shape == native_u8.shape
        assert np.max(np.abs(cli_u8.astype(np.int16) - native_u8.astype(np.int16))) <= 1

    native_gif = _save_gif(native_u8, fps, tmp_path / "native.gif")
    reference_gif = _save_gif(reference_u8, fps, tmp_path / "reference.gif")

    frame_psnrs = [_psnr(a, b) for a, b in zip(native_u8, reference_u8, strict=True)]
    mean_psnr = float(np.mean(frame_psnrs))
    min_psnr = float(np.min(frame_psnrs))
    thumb_psnrs = [
        _psnr(
            np.asarray(Image.fromarray(a).resize((256, 144), Image.Resampling.BOX)),
            np.asarray(Image.fromarray(b).resize((256, 144), Image.Resampling.BOX)),
        )
        for a, b in zip(native_u8, reference_u8, strict=True)
    ]
    thumbnail_psnr = float(np.mean(thumb_psnrs))
    print(
        f"hunyuan_video1_5 {case['name']}: mean_psnr={mean_psnr:.2f} dB, "
        f"min_psnr={min_psnr:.2f} dB, thumbnail_psnr={thumbnail_psnr:.2f} dB"
    )

    # Per-case floors from manifest, calibrated on NVIDIA B300 (BF16, TF32 off):
    # - scene: healthy 15.72/14.25/16.07 dB vs Diffusers BF16 default SDPA (22.44 dB vs math SDPA;
    #   Diffusers efficient vs math SDPA = 18.40 dB); negative controls 7.24-9.67 dB.
    # - glyph: healthy 25.38/24.64/26.36 dB; glyph-disabled control 12.90/12.76/13.13 dB.
    # - fp8-glyph (against Diffusers BF16): healthy 15.06/14.67/15.38 dB on B200, 16.07/15.67/16.46
    #   on B300 and 12.90/12.77/13.15 dB on GB300 (the sign still reads "OPEN"; FP8 moves the
    #   layout, which PSNR cannot tell from a glyph-disabled run); activation scales x0.1 and x0.3
    #   give 9.07 to 9.53 dB. The BF16 glyph case checks the glyph path.
    mean_minimum = float(case["mean_psnr_min"])
    min_minimum = float(case["min_psnr_min"])
    thumbnail_minimum = float(case["thumbnail_psnr_min"])

    record_evidence("native", {"video": native_gif, "shape": list(native_u8.shape)})
    record_evidence("reference", {"video": reference_gif, "shape": list(reference_u8.shape)})
    record_evidence(
        "reference_comparison",
        {
            "label": case["name"],
            "scope": "independent_reference",
            "enforced": True,
            "native": native_gif,
            "reference": reference_gif,
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": value,
                    "operator": ">=",
                    "expected": minimum,
                    "passed": value >= minimum,
                }
                for name, label, value, minimum in (
                    ("mean_psnr", "Mean frame PSNR (dB)", mean_psnr, mean_minimum),
                    ("min_psnr", "Minimum frame PSNR (dB)", min_psnr, min_minimum),
                    (
                        "thumbnail_psnr",
                        "Mean 256×144 thumbnail PSNR (dB)",
                        thumbnail_psnr,
                        thumbnail_minimum,
                    ),
                )
            ]
            + [
                {
                    "name": "guidance_agreements",
                    "label": "Matching native and reference guidance scale",
                    "scope": "independent_reference",
                    "actual": guidance_agreements,
                    "operator": "==",
                    "expected": 1,
                    "passed": guidance_agreements == 1,
                }
            ],
        },
    )
    assert mean_psnr >= mean_minimum
    assert min_psnr >= min_minimum
    assert thumbnail_psnr >= thumbnail_minimum
