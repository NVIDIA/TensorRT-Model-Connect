# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native SkyReels V2 output to Diffusers from the same replay file."""

from concurrent.futures import ProcessPoolExecutor
import html
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import pytest

from families.skyreels_v2.profile import Profile
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, mark_loaded, record_evidence


FAMILY = "skyreels_v2"
MANIFESTS = {
    path.stem: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted(Path(__file__).with_name("manifests").glob("*.json"))
}
# Every testcase, by name: (manifest, testcase).
CASES = {
    case["name"]: (manifest, case)
    for manifest in MANIFESTS.values()
    for case in manifest["testcases"]
}


def _selector(values):
    return {item.strip() for value in (values or ()) for item in value.split(",") if item.strip()}


def _selected(request):
    config = request.config
    models = _selector(config.getoption("--e2e-model"))
    source = config.getoption("--e2e-models-file")
    if source:
        models.update(
            item
            for line in Path(source).read_text(encoding="utf-8").splitlines()
            if (item := line.strip()) and not item.startswith("#")
        )
    cases = _selector(config.getoption("--e2e-testcase"))
    if not models and not cases:
        pytest.skip("SkyReels V2 E2E requires explicit selection")
    own_models = {FAMILY, *(manifest["name"] for manifest in MANIFESTS.values()), *CASES}
    if models and models.isdisjoint(own_models):
        pytest.skip("another family was selected")
    if cases and cases.isdisjoint(CASES):
        families = Path(config.rootpath) / "families"
        collected_selectors = own_models.copy()
        matching_selectors = set()
        for item in request.session.items:
            name = getattr(item, "originalname", None) or ""
            case = getattr(getattr(item, "callspec", None), "params", {}).get("case_name")
            if not isinstance(case, str) or not re.fullmatch(r"test_.*e2e", name):
                continue
            if not item.path.is_relative_to(families):
                continue
            owner = item.path.relative_to(families).parts[0]
            selectors = {owner, case}
            collected_selectors.update(selectors)
            if owner != FAMILY and case in cases:
                matching_selectors.update(selectors)
        # Manifest aliases may be absent from collection metadata. Let the
        # matching family interpret them when its exact testcase is collected.
        if matching_selectors and (
            not models or models & matching_selectors or models - collected_selectors
        ):
            pytest.skip("another family's testcase was selected")
        pytest.fail(f"no SkyReels V2 E2E testcase matches {sorted(cases)}")


def _check_tokenizer(model_dir, build_dir, prompt):
    from ftfy import fix_text
    from tokenizers import Tokenizer

    config_file = model_dir / "tokenizer/tokenizer.json"
    tokenizer = Tokenizer.from_file(str(config_file))
    tokenizer.enable_truncation(max_length=512)
    cases = (
        prompt,
        "",
        "猫在阳光下。",
        "猫 龘龘 猫",
        "Ａ ‘toy’ &copy; caf&eacute;",
        "A <extra_id_1> toy",
        "Ａ &#x74;rain &amp; tea",
        "AT&T; and R&D play rock&roll",
        "&#xFF21;\n<toy>",
        "&#xFF21;\nx<y\n&amp;amp;amp;amp;",
        "＆#xFF21;",
        "&amp;amp;amp;amp;amp;amp;#65;",
        "a\x0bb\x1fc",
        "&#11;x",
        "left\t\nright",
        "A toy " * 520,
    )
    prompts = "".join(json.dumps(text, ensure_ascii=False) + "\n" for text in cases)
    outcome = subprocess.run(
        [str(build_dir / "test_skyreels_tokenizer"), str(config_file)],
        input=prompts,
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=60,
    )
    assert outcome.returncode == 0, (
        f"Native tokenizer exited with {outcome.returncode}\n{outcome.stderr}\n{outcome.stdout}"
    )
    actual = [json.loads(line) for line in outcome.stdout.splitlines()]
    expected = [
        tokenizer.encode(
            re.sub(r"\s+", " ", html.unescape(html.unescape(fix_text(text)))).strip()
        ).ids
        for text in cases
    ]
    assert actual == expected
    assert len(actual[-1]) == 512 and actual[-1][-1] == 1
    return {
        "prompt_native_ids": actual[0],
        "prompt_reference_ids": expected[0],
        "negative_prompt_native_ids": actual[1],
        "negative_prompt_reference_ids": expected[1],
        "exactly_matching_prompt_count": sum(a == e for a, e in zip(actual, expected, strict=True)),
        "expected_prompt_count": len(expected),
    }


def _selected_case(request, case_name):
    """Skip a SkyReels V2 testcase that the selection does not name."""
    config = request.config
    manifest, _ = CASES[case_name]
    models = _selector(config.getoption("--e2e-model"))
    cases = _selector(config.getoption("--e2e-testcase"))
    if cases and case_name not in cases:
        pytest.skip("another SkyReels V2 testcase was selected")
    if models and FAMILY not in models and models.isdisjoint({manifest["name"], case_name}):
        pytest.skip("another SkyReels V2 manifest was selected")


def _native(binary, runtime, bundle, output, latents, prompt, steps):
    from PIL import Image

    result = subprocess.run(
        [
            str(binary),
            "generate-video",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--output",
            str(output),
            "--prompt",
            prompt,
            "--initial-latents-raw",
            str(latents),
            "--num-steps",
            str(steps),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=7200,
    )
    assert result.returncode == 0, (
        f"Native generation exited with {result.returncode}\n{result.stderr}\n{result.stdout}"
    )
    payload = json.loads(result.stdout)
    images = []
    for frame in payload["frames"]:
        with Image.open(frame) as image:
            assert image.mode == "RGB"
            images.append(np.asarray(image, dtype=np.float32) / 255.0)
    np.testing.assert_allclose(
        payload["timestamps_seconds"], np.arange(len(images)) / 24.0, rtol=0.0, atol=1e-9
    )
    assert payload["conditioned_prefix_frames"] == 0
    return np.stack(images)


def _reference(model_dir, latents, prompt, profile, steps):
    import torch
    from diffusers import AutoencoderKLWan, SkyReelsV2Pipeline, UniPCMultistepScheduler
    from transformers import UMT5EncoderModel

    vae = AutoencoderKLWan.from_pretrained(
        model_dir, subfolder="vae", torch_dtype=torch.float32, local_files_only=True
    )
    # The encoder-only checkpoint has shared.weight and no separate
    # encoder.embed_tokens.weight. Its export version passed shared directly
    # to the encoder stack. Restore that alias with the current loader.
    text_encoder, loading = UMT5EncoderModel.from_pretrained(
        model_dir / "text_encoder",
        dtype=torch.bfloat16,
        tie_word_embeddings=True,
        output_loading_info=True,
        local_files_only=True,
    )
    assert not loading["missing_keys"], loading
    assert not loading["mismatched_keys"], loading
    assert text_encoder.encoder.embed_tokens.weight is text_encoder.shared.weight
    pipe = SkyReelsV2Pipeline.from_pretrained(
        model_dir,
        vae=vae,
        text_encoder=text_encoder,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=8.0)
    pipe.enable_model_cpu_offload()
    raw = np.fromfile(latents, dtype="<f4").reshape(profile.latent_shape)
    with torch.inference_mode():
        video = pipe(
            prompt=prompt,
            latents=torch.from_numpy(raw).to("cuda"),
            height=profile.height,
            width=profile.width,
            num_frames=profile.frames,
            num_inference_steps=steps,
            guidance_scale=6.0,
            max_sequence_length=512,
            output_type="np",
        ).frames
    return np.asarray(video[0], dtype=np.float32)


def _save_video(path, frames):
    import imageio.v2 as imageio

    pixels = np.rint(np.clip(frames, 0, 1) * 255).astype(np.uint8)
    imageio.mimwrite(path, pixels, fps=24, codec="libx264", quality=8, macro_block_size=1)


def _score(native_frames, reference_frames):
    delta = np.asarray(native_frames, dtype=np.float64) - reference_frames
    mean_square = np.mean(np.square(delta), axis=(1, 2, 3))
    return -10.0 * np.log10(np.maximum(mean_square, 1.0e-12))


# Minimum and mean frame PSNR (dB) against Diffusers BF16, per build variant.
# BF16: the 17-frame replay scored 22.90/23.39 dB (minimum/mean) with
# matched attention and RoPE. The two-window control scored 18.05/19.15 dB.
# FP8 (TensorRT 11.5.0.63, B300): 17.64/18.42 dB; with the activation scales x0.3
# 14.33/14.67 dB and x0.1 about 10 dB, so both under-scaled builds fail.
# NVFP4 (TensorRT 11.5.0.63): 16.10/17.18 dB on B200 and 19.69/20.45 dB on B300; with the
# activation scales x0.3 13.1/13.8 dB and x0.1 about 10 dB on both.
PSNR_LIMITS = {"bf16": (21.0, 22.0), "fp8": (16.0, 17.0), "nvfp4": (14.5, 15.5)}


def _psnr_checks(native, reference, variant="bf16"):
    scores = _score(native, reference)
    minimum, mean = PSNR_LIMITS[variant]
    return [
        _comparison_check("minimum_frame_psnr", float(scores.min()), ">=", minimum),
        _comparison_check("mean_frame_psnr", float(scores.mean()), ">=", mean),
    ]


def _comparison_check(name, value, operator, limit):
    return {
        "name": name,
        "label": name.replace("_", " "),
        "scope": "independent_reference",
        "actual": value,
        "operator": operator,
        "expected": limit,
        "passed": value == limit if operator == "==" else value >= limit,
    }


def _assert_comparison(checks):
    for check in checks:
        assert check["passed"], (
            f"{check['name']}: {check['actual']} does not meet {check['operator']} {check['expected']}"
        )


def test_psnr_rejects_one_corrupt_frame():
    reference = np.ones((3, 4, 4, 3), dtype=np.float32)
    native = reference.copy()
    _assert_comparison(_psnr_checks(native, reference))
    native[1] = 0
    assert _score(native, reference).mean() > 22.0
    with pytest.raises(AssertionError, match="minimum_frame_psnr"):
        _assert_comparison(_psnr_checks(native, reference))


def test_case_selector_uses_collected_case_names_for_mixed_models(tmp_path):
    from types import SimpleNamespace

    def request_for(model, collected_case, owner="other", requested_case="the-selected-case"):
        opts = {
            "--e2e-model": [f"{FAMILY},{model}" if model else FAMILY],
            "--e2e-testcase": [requested_case],
            "--e2e-models-file": None,
        }
        item = SimpleNamespace(
            originalname="test_official_checkpoint_e2e",
            path=tmp_path / "families" / owner / "tests" / "test_e2e.py",
            callspec=SimpleNamespace(params={"case_name": collected_case}),
        )
        return SimpleNamespace(
            config=SimpleNamespace(getoption=opts.get, rootpath=tmp_path),
            session=SimpleNamespace(
                items=[
                    item,
                    SimpleNamespace(
                        originalname="test_e2e",
                        path=tmp_path / "families" / "other" / "tests" / "test_e2e.py",
                        callspec=SimpleNamespace(params={"case_name": "other-case"}),
                    ),
                ]
            ),
        )

    zaya_case = "zaya1-8b-bf16-capital"
    with pytest.raises(pytest.skip.Exception, match="another family's testcase"):
        _selected(request_for("zaya1-8b-bf16", zaya_case, owner="zaya", requested_case=zaya_case))

    for model in ("other", "the-selected-case"):
        with pytest.raises(pytest.skip.Exception, match="another family's testcase"):
            _selected(request_for(model, "the-selected-case"))
    with pytest.raises(pytest.fail.Exception, match="no SkyReels V2 E2E testcase matches"):
        _selected(request_for("other", "unselected"))
    with pytest.raises(pytest.fail.Exception, match="no SkyReels V2 E2E testcase matches"):
        _selected(request_for("other", "the-selected-case", owner="unselected-family"))
    with pytest.raises(pytest.fail.Exception, match="no SkyReels V2 E2E testcase matches"):
        _selected(request_for(None, "the-selected-case"))


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_e2e(case_name, request, tmp_path):
    _selected(request)
    _selected_case(request, case_name)
    from huggingface_hub import snapshot_download

    manifest, case = CASES[case_name]
    variant = manifest.get("quantization") or manifest["precision"]
    assert case["test_type"] == "diffusion"
    model_dir = Path(
        snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )
    binary = Path(os.environ["TRTMC_BINARY"]).resolve(strict=True)
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve(strict=True)
    profile = Profile(
        manifest["image_width"],
        manifest["image_height"],
        manifest["video_num_frames"],
    )
    bundle = tmp_path / manifest["bundle"]
    prompt = case["test_prompt"]
    with evidence_stage("tokenizer"):
        tokenizer = _check_tokenizer(model_dir, Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]), prompt)
        record_evidence("tokenizer", tokenizer)
    latents = tmp_path / "initial-latents.raw"
    np.random.default_rng(case["seed"]).standard_normal(
        profile.latent_shape, dtype=np.float32
    ).astype("<f4").tofile(latents)
    record_evidence(
        "inputs",
        {
            "prompt": prompt,
            "initial_latents": latents,
            "shape": profile.latent_shape,
            "seed": case["seed"],
            "steps": case["num_inference_steps"],
        },
    )
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=FAMILY,
                task=manifest["task"],
                backend=manifest["backend"],
                precision=manifest["precision"],
                quantization=manifest.get("quantization"),
                tensor_parallel_size=manifest["tensor_parallel_size"],
                context_parallel_size=manifest["context_parallel_size"],
                image_width=profile.width,
                image_height=profile.height,
                video_num_frames=profile.frames,
            )
        )
    with evidence_stage("native"):
        native = _native(
            binary,
            runtime,
            bundle,
            tmp_path / "frames",
            latents,
            prompt,
            case["num_inference_steps"],
        )
    mark_loaded()
    with evidence_stage("reference"):
        # TensorRT and the reference may load different CUDA library builds
        # into one process. The reference reads the same replay in its own process.
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as executor:
            reference = executor.submit(
                _reference, model_dir, latents, prompt, profile, case["num_inference_steps"]
            ).result()

    expected_shape = (profile.frames, profile.height, profile.width, 3)
    for video in (native, reference):
        assert video.shape == expected_shape
        assert np.isfinite(video).all()
        assert 0.0 <= video.min() <= video.max() <= 1.0
        assert np.mean(np.std(video, axis=(1, 2))) > 0.025

    native_path = tmp_path / "native.mp4"
    reference_path = tmp_path / "reference.mp4"
    _save_video(native_path, native)
    _save_video(reference_path, reference)
    dimensions = f"{profile.width} × {profile.height}"
    record_evidence(
        "native", {"text": f"{len(native)} frames at {dimensions}", "video": native_path}
    )
    record_evidence(
        "reference", {"text": f"{len(reference)} frames at {dimensions}", "video": reference_path}
    )

    checks = _psnr_checks(native, reference, variant)
    checks.append(
        _comparison_check(
            "tokenizer_exact_matches",
            tokenizer["exactly_matching_prompt_count"],
            "==",
            tokenizer["expected_prompt_count"],
        )
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Native video vs. Diffusers with identical prompt and starting latents",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": checks,
        },
    )
    _assert_comparison(checks)
