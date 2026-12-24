# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify an Allegro video through the CLI and public C/C++ SDKs."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, record_evidence

FAMILY = "allegro"
TASKS = frozenset({"text_to_video"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
DEFAULT_FPS = 15.0
SDK_LANGUAGES = {"c": "C", "cpp": "C++"}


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
OWN_NAMES = frozenset({FAMILY, *CASES, *(manifest["name"] for _, manifest, _ in CASES.values())})
UNMATCHED_TESTCASES = "unmatched-testcase-selection"


def _filters(config) -> tuple[set[str], set[str]]:
    model_filters = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcase_filters = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    return model_filters, testcase_filters


def _collected_cases(items) -> set[str]:
    cases = set()
    for item in items:
        if not re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or ""):
            continue
        parameters = getattr(getattr(item, "callspec", None), "params", {})
        if "case_name" in parameters:
            cases.add(str(parameters["case_name"]))
        elif isinstance(parameters.get("case"), dict) and "name" in parameters["case"]:
            cases.add(str(parameters["case"]["name"]))
    cases.discard(UNMATCHED_TESTCASES)
    return cases


def _require_collected_testcases(config, items) -> None:
    _, testcase_filters = _filters(config)
    if not testcase_filters & _collected_cases(items):
        pytest.fail(
            f"--e2e-testcase {', '.join(sorted(testcase_filters))} matches no E2E case "
            f"collected in this session; {FAMILY}'s testcases are {', '.join(sorted(CASES))}"
        )
    pytest.skip(f"no {FAMILY} testcase is selected")


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters, testcase_filters = _filters(config)
    if not model_filters and not testcase_filters:
        return sorted(CASES), False
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or manifest["name"] in model_filters
        )
        if model_match and (not testcase_filters or name in testcase_filters):
            selected.append(name)
    if not selected and model_filters & OWN_NAMES:
        raise pytest.UsageError(
            f"no {FAMILY} testcase matches the explicit selection (--e2e-testcase "
            f"{', '.join(sorted(testcase_filters))}); its testcases are {', '.join(sorted(CASES))}"
        )
    if not selected and not model_filters:
        return [UNMATCHED_TESTCASES], True
    return sorted(selected), True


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


def _model_dir(manifest: dict) -> Path:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        return _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot)


def _runtime() -> tuple[Path, Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    native_build = _required_path(
        os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR"
    )
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    return binary, runtime_root, native_build


def _environment(runtime_root: Path) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    return env


def _build(model_dir: Path, bundle: Path, manifest: dict) -> None:
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            image_height=manifest["image_height"],
            image_width=manifest["image_width"],
            video_num_frames=manifest["video_num_frames"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            quantization=manifest.get("quantization"),
        )
    )


def _run_checked(args, runtime_root):
    completed = subprocess.run(
        args,
        capture_output=True,
        text=True,
        env=_environment(runtime_root),
        timeout=3600,
    )
    if completed.returncode:
        raise AssertionError(
            f"{Path(args[0]).name} failed (exit {completed.returncode})"
            f"\nstdout: {completed.stdout[-4000:]}"
            f"\nstderr: {completed.stderr[-4000:]}"
        )
    return completed


def _native_cli(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    case: dict,
    directory: Path,
) -> tuple[np.ndarray, dict]:
    from PIL import Image

    args = [
        str(binary),
        "generate-video",
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        "--prompt",
        str(case["prompt"]),
        "--output",
        str(directory),
        "--seed",
        str(case["seed"]),
        "--num-steps",
        str(case["num_steps"]),
        "--guidance-scale",
        str(case["guidance_scale"]),
    ]
    if case.get("negative_prompt"):
        args += ["--set", f"negative_prompt={case['negative_prompt']}"]
    if "fps" in case:
        args += ["--set", f"fps={case['fps']}"]
    completed = _run_checked(args, runtime_root)
    payloads = [line for line in completed.stdout.splitlines() if line.startswith("{")]
    assert len(payloads) == 1, f"generate-video printed no single result: {completed.stdout[-500:]}"
    payload = json.loads(payloads[0])
    frames = []
    for path in payload["frames"]:
        with Image.open(path) as image:
            frames.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
    frames = np.stack(frames)
    return frames, payload


def _sdk_frames(
    native_build: Path,
    runtime_root: Path,
    bundle: Path,
    case: dict,
    tmp_path: Path,
) -> dict[str, np.ndarray]:
    frames = {}
    for language in SDK_LANGUAGES:
        consumer = native_build / f"test_{FAMILY}_sdk_{language}"
        assert consumer.is_file(), f"build the family-owned SDK consumer: {consumer.name}"
        output = tmp_path / f"sdk-{language}.f32"
        completed = _run_checked(
            [
                str(consumer),
                str(bundle),
                str(runtime_root),
                str(case["prompt"]),
                str(case.get("negative_prompt", "")),
                str(case["seed"]),
                str(case["num_steps"]),
                str(case["guidance_scale"]),
                str(float(case.get("fps", DEFAULT_FPS))),
                str(output),
            ],
            runtime_root,
        )
        payloads = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        assert len(payloads) == 1, f"the {language} SDK consumer must print one result"
        payload = json.loads(payloads[0])
        assert payload["task"] == "text_to_video"
        values = np.fromfile(output, dtype=np.float32)
        frames[language] = values.reshape(payload["frames"], payload["height"], payload["width"], 3)
    return frames


def _host_binary(native_build):
    listing = subprocess.check_output(
        ["ctest", "--test-dir", str(native_build), "-R", "^allegro_host$", "--show-only=json-v1"],
        text=True,
        timeout=30,
    )
    tests = json.loads(listing)["tests"]
    assert len(tests) == 1 and tests[0]["name"] == "allegro_host"
    return _required_path(tests[0]["command"][0], "configured Allegro host helper")


def _verify_tokenizer(model_dir, native_build, case, directory):
    from transformers import AutoTokenizer

    from families.allegro.tokenizer_asset import tokenizer_json

    native = _host_binary(native_build)
    assert native.is_file(), f"build the family-owned host test: {native.name}"
    asset = directory / "tokenizer.json"
    asset.write_bytes(tokenizer_json(model_dir, 32128))
    reference = AutoTokenizer.from_pretrained(model_dir / "tokenizer", local_files_only=True)
    prompts = {
        "request": case["prompt"],
        "negative": case["negative_prompt"],
        "empty": "",
        "unicode_lowercase": "ZÜRICH Café É",
        "unigram_metaspace": "hello▁world",
        "unknown_run": "hello 𐍈🫧 world",
        "added_tokens": "hello  <extra_id_0> </s> <extra_id_99>  world",
        "truncation": "word " * 700,
    }
    expected = []
    for name, prompt in prompts.items():
        result = reference(
            prompt.lower().strip(), padding="max_length", truncation=True, max_length=512
        )
        expected.append(
            {
                "name": name,
                "ids": result.input_ids,
                "used": sum(result.attention_mask),
            }
        )
    cases = directory / "tokenizer-cases.json"
    cases.write_text(
        json.dumps([{"name": name, "prompt": prompt} for name, prompt in prompts.items()]),
        encoding="utf-8",
    )
    result = subprocess.run(
        [str(native), str(asset), str(cases)], timeout=30, text=True, capture_output=True
    )
    try:
        actual = json.loads(result.stdout) if result.returncode == 0 else []
    except json.JSONDecodeError:
        actual = []
    if not isinstance(actual, list):
        actual = []
    matching = sum(e == a for e, a in zip(expected, actual))
    passed = matching == len(expected) == len(actual)
    diagnostics = {
        "exit_code": result.returncode,
        "stderr": result.stderr.strip(),
        "reported_cases": len(actual),
    }
    if not actual:
        diagnostics["stdout"] = result.stdout[:256]
    return (
        prompts,
        expected,
        actual,
        matching if passed or matching < len(expected) else 0,
        diagnostics,
    )


def _replay_noise(host, shape, case, directory):
    path = directory / "ancestral-noise.f32"
    with path.open("wb") as stream:
        subprocess.run(
            [str(host), "--noise", str(case["seed"]), str(np.prod(shape)), str(case["num_steps"])],
            stdout=stream,
            check=True,
            timeout=60,
        )
    expected = (1 + case["num_steps"], *shape)
    assert path.stat().st_size == np.prod(expected) * np.dtype(np.float32).itemsize
    noise = np.memmap(path, mode="r", dtype=np.float32, shape=expected)
    assert np.isfinite(noise).all()
    return noise


def _official(model_dir, manifest, case, noise, late_state=None):
    import torch
    from diffusers import AllegroPipeline, AutoencoderKLAllegro
    from diffusers.schedulers import scheduling_euler_ancestral_discrete as euler
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import T5EncoderModel

    frames, height, width = (
        manifest["video_num_frames"],
        manifest["image_height"],
        manifest["image_width"],
    )
    matmul = torch.get_float32_matmul_precision()
    cudnn = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        vae = AutoencoderKLAllegro.from_pretrained(
            model_dir / "vae", local_files_only=True, torch_dtype=torch.float32
        )
        vae.enable_tiling()
        encoder = T5EncoderModel.from_pretrained(
            model_dir / "text_encoder", local_files_only=True, torch_dtype=torch.float32
        )
        pipe = AllegroPipeline.from_pretrained(
            model_dir,
            vae=vae,
            text_encoder=encoder,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
        ).to("cuda")
        assert pipe.text_encoder.dtype == torch.float32
        assert pipe.transformer.dtype == torch.bfloat16 and pipe.vae.dtype == torch.float32
        encode_prompt = pipe.encode_prompt

        def encode_conditioning(*args, **kwargs):
            positive, mask, negative, negative_mask = encode_prompt(*args, **kwargs)
            assert positive.dtype == torch.float32
            if negative is not None:
                assert negative.dtype == torch.float32
                negative = negative.to(torch.bfloat16)
            return positive.to(torch.bfloat16), mask, negative, negative_mask

        pipe.set_progress_bar_config(disable=True)
        replayed = 0
        forward = pipe.transformer.forward

        def sequential_guidance(**kwargs):
            # Classifier-free guidance branches are independent. Bound the memory
            # cost of full-resolution self-attention by evaluating one at a time.
            fields = (
                "hidden_states",
                "encoder_hidden_states",
                "encoder_attention_mask",
                "timestep",
            )
            with sdpa_kernel(
                [
                    SDPBackend.FLASH_ATTENTION,
                    SDPBackend.EFFICIENT_ATTENTION,
                    SDPBackend.CUDNN_ATTENTION,
                ]
            ):
                outputs = [
                    forward(
                        **{**kwargs, **{name: kwargs[name][index : index + 1] for name in fields}}
                    )[0]
                    for index in range(kwargs["hidden_states"].shape[0])
                ]
            return (torch.cat(outputs),)

        def ancestral_noise(shape, *, dtype, device, **_kwargs):
            nonlocal replayed
            replayed += 1
            assert replayed <= case["num_steps"]
            draw = noise[replayed]
            assert tuple(shape) == draw.shape
            replay = torch.from_numpy(draw.copy()).to(device=device, dtype=dtype)
            np.testing.assert_array_equal(replay.float().cpu().numpy(), draw)
            return replay

        def capture_suffix(_pipe, index, _timestep, tensors):
            if late_state is not None and index == case["num_steps"] - 3:
                late_state.append(tensors["latents"].cpu().clone())
            return tensors

        with torch.inference_mode(), pytest.MonkeyPatch.context() as patch:
            patch.setattr(euler, "randn_tensor", ancestral_noise)
            patch.setattr(pipe.transformer, "forward", sequential_guidance)
            patch.setattr(pipe, "encode_prompt", encode_conditioning)
            output = pipe(
                prompt=case["prompt"],
                negative_prompt=case["negative_prompt"],
                height=height,
                width=width,
                num_frames=frames,
                num_inference_steps=case["num_steps"],
                guidance_scale=case["guidance_scale"],
                latents=torch.from_numpy(noise[0].copy()).to(torch.bfloat16),
                clean_caption=False,
                callback_on_step_end=capture_suffix,
                output_type="np",
            ).frames[0]
        assert replayed == case["num_steps"]
        return np.asarray(output, dtype=np.float32)
    finally:
        torch.set_float32_matmul_precision(matmul)
        torch.backends.cudnn.allow_tf32 = cudnn


def _rgb8(frames):
    assert np.isfinite(frames).all()
    assert 0.0 <= frames.min() <= frames.max() <= 1.0
    return (255.0 * frames + 0.5).astype(np.uint8)


def _min_psnr(native, reference):
    assert native.shape == reference.shape and native.ndim == 4
    error = np.array(
        [
            np.mean((left.astype(np.float32) - right) ** 2, dtype=np.float64)
            for left, right in zip(native, reference, strict=True)
        ]
    )
    return float(np.min(10.0 * np.log10(255.0**2 / np.maximum(error, 1e-6))))


def _animation(frames, fps, path):
    from PIL import Image

    if not evidence_enabled():
        return None
    height, width = frames.shape[1:3]
    preview_width = min(width, 480)
    preview_height = round(height * preview_width / width)
    first, *rest = (
        Image.fromarray(frame).resize((preview_width, preview_height), Image.Resampling.LANCZOS)
        for frame in frames
    )
    first.save(path, save_all=True, append_images=rest, duration=round(1000 / fps), loop=0)
    return path


def _check(name, label, actual, operator, expected, *, scope="independent_reference"):
    from operator import eq, ge, le

    compare = {"==": eq, ">=": ge, "<=": le}[operator]
    return {
        "name": name,
        "label": label,
        "scope": scope,
        "actual": actual,
        "operator": operator,
        "expected": expected,
        "passed": bool(compare(actual, expected)),
    }


def _scene_checks(native, reference):
    from families.allegro.tests.reference_checks import (
        SAILBOAT_BOUNDS,
        sailboat_controls,
        sailboat_health,
    )

    checks = []
    for provider, video in (("Native", native), ("Reference", reference)):
        health = sailboat_health(video)
        for feature, (low, high) in SAILBOAT_BOUNDS.items():
            if low:
                checks.append(
                    _check(
                        f"{provider}_{feature}_min",
                        f"{provider} {feature} minimum",
                        health[feature],
                        ">=",
                        low,
                        scope="contract",
                    )
                )
            if high < 1:
                checks.append(
                    _check(
                        f"{provider}_{feature}_max",
                        f"{provider} {feature} maximum",
                        health[feature],
                        "<=",
                        high,
                        scope="contract",
                    )
                )
    controls = sailboat_controls(reference)
    checks.extend(
        [
            _check(
                "rgb_swapped_rejected",
                "RGB-swapped water fraction",
                controls["RGB-swapped"]["blue_water"],
                "<=",
                0.25,
                scope="contract",
            ),
            _check(
                "frozen_rejected",
                "Frozen control frame motion",
                controls["frozen"]["motion"],
                "==",
                0.0,
                scope="contract",
            ),
        ]
    )
    return checks


def test_e2e(case_name, tmp_path, request):
    if case_name == UNMATCHED_TESTCASES:
        _require_collected_testcases(request.config, request.session.items)
    _, manifest, case = CASES[case_name]
    binary, runtime_root, native_build = _runtime()
    model_dir = _model_dir(manifest)
    bundle = tmp_path / manifest["bundle"]
    _build(model_dir, bundle, manifest)
    native_start = time.monotonic()
    native, payload = _native_cli(binary, runtime_root, bundle, case, tmp_path / "native")
    record_evidence(
        "native_timing",
        {
            "cli_seconds": time.monotonic() - native_start,
            "inference_ms": payload["inference_ms"],
        },
    )
    shape = (manifest["video_num_frames"], manifest["image_height"], manifest["image_width"], 3)
    assert native.shape == shape
    np.testing.assert_allclose(
        payload["timestamps_seconds"], np.arange(shape[0]) / case["fps"], rtol=0, atol=1e-6
    )
    # Exercise CLI and both SDK entry points with the same lightweight smoke
    # request. The separate full trajectory below is the semantic proof.
    smoke = {**case, "num_steps": 2}
    smoke_cli, _ = _native_cli(binary, runtime_root, bundle, smoke, tmp_path / "sdk-smoke")
    per_sdk_error = {}
    for language, values in _sdk_frames(
        native_build, runtime_root, bundle, smoke, tmp_path
    ).items():
        assert values.shape == shape
        difference = np.abs(_rgb8(values).astype(np.int16) - smoke_cli)
        per_sdk_error[language] = int(difference.max())

    (
        tokenizer_inputs,
        tokenizer_reference,
        tokenizer_native,
        tokenizer_matches,
        tokenizer_details,
    ) = _verify_tokenizer(model_dir, native_build, case, tmp_path)
    tokenizer_passed = tokenizer_matches == len(tokenizer_reference)
    from families.allegro.model import latent_shape
    from families.allegro.tests.reference_checks import matched_checks

    host = _host_binary(native_build)
    noise = _replay_noise(host, latent_shape(*shape[:3]), case, tmp_path)
    late_state = []
    reference = _rgb8(_official(model_dir, manifest, case, noise, late_state))
    assert len(late_state) == 1
    native_schedule = json.loads(
        subprocess.check_output(
            [str(host), "--schedule", str(case["num_steps"])],
            timeout=30,
        )
    )
    t5, dit, vae, short_psnr = matched_checks(
        bundle,
        model_dir,
        case,
        noise,
        late_state[0],
        native_schedule,
    )
    record_evidence("noise_replay", {"initial_tensors": 1, "step_tensors": len(noise) - 1})
    assert reference.shape == shape
    psnr = _min_psnr(native, reference)
    record_evidence("full_trajectory_worst_frame_psnr", psnr)
    changed_frames = sum(
        not np.array_equal(left, right) for left, right in zip(native[:-1], native[1:], strict=True)
    )

    native_file = _animation(native, case["fps"], tmp_path / "native.gif")
    reference_file = _animation(reference, case["fps"], tmp_path / "reference.gif")
    record_evidence(
        "inputs",
        {
            "prompt": case["prompt"],
            "negative_prompt": case["negative_prompt"],
            "seed": case["seed"],
            "num_steps": case["num_steps"],
            "guidance_scale": case["guidance_scale"],
            "fps": case["fps"],
            "video_shape": list(shape),
        },
    )
    record_evidence("tokenizer_inputs", tokenizer_inputs)
    record_evidence("tokenizer_reference", tokenizer_reference)
    record_evidence("tokenizer_native", tokenizer_native)
    record_evidence("tokenizer_status", tokenizer_details)
    record_evidence(
        "native", {"text": f"TensorRT generated {shape[0]} frames.", "video": native_file}
    )
    record_evidence(
        "reference", {"text": f"Diffusers generated {shape[0]} frames.", "video": reference_file}
    )
    # A quantized transformer (manifest ``quantization``) sets its own DiT and replay bounds.
    dit_limit = case.get("dit_nrmse_max", 5e-3)
    checks = [
        _check("t5_nrmse", "T5 matched-tensor NRMSE", t5, "<=", 1e-4),
        _check("dit_nrmse", "DiT worst single-step NRMSE", dit, "<=", dit_limit),
        # The BF16 VAE decoder against the Diffusers FP32 decoder (FP32 engine: about 1e-6).
        _check("vae_nrmse", "VAE matched-tile NRMSE", vae, "<=", 2e-2),
        _check(
            "short_psnr",
            "Two-step replay tile PSNR (dB)",
            short_psnr,
            ">=",
            case.get("short_psnr_min", 25.0),
        ),
        _check(
            "tokenizer_parity",
            "Exact tokenizer parity cases",
            tokenizer_matches,
            "==",
            len(tokenizer_reference),
        ),
        _check(
            "changed_frames",
            "Non-identical consecutive output frames",
            changed_frames,
            "==",
            shape[0] - 1,
            scope="contract",
        ),
        *[
            _check(
                f"sdk_{language}_max_lsb",
                f"{language} SDK maximum RGB difference",
                error,
                "<=",
                1,
                scope="contract",
            )
            for language, error in per_sdk_error.items()
        ],
        *_scene_checks(native, reference),
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "Allegro text-to-video request",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_file,
            "reference": reference_file,
            "checks": checks,
        },
    )
    assert tokenizer_passed, f"Native tokenizer parity failed: {tokenizer_details}"
    assert t5 < 1e-4 and dit < dit_limit and vae < 2e-2
    assert all(row["passed"] for row in checks), [row for row in checks if not row["passed"]]
