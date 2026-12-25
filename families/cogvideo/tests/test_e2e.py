# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native CLI, public SDK and official-pipeline E2E for cogvideo.

The native runtime draws initial latents from the exact PyTorch CPU MT19937 +
Box-Muller generator stream (``torch.Generator("cpu").manual_seed(seed)``) and
matches ``CogVideoXPipeline`` with ``CogVideoXDDIMScheduler`` and
``T5EncoderModel``. Each selected testcase validates:
- exact host parity for the checkpoint's T5 tokenizer, DDIM scheduler, RNG and
  timestep embedding;
- native ``trtmc generate-video`` CLI output and public C/C++ SDK parity;
- visual and numeric parity (PSNR per frame and mean PSNR) against the official
  ``diffusers.CogVideoXPipeline`` on the same prompt, seed and initial latents.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "cogvideo"
TASKS = frozenset({"text_to_video"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
DEFAULT_FPS = 8.0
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


def _thresholds(case_name: str) -> dict:
    path = TEST_ROOT / "thresholds" / f"{case_name}.json"
    assert path.is_file(), f"selected {FAMILY} E2E requires exact thresholds: {path}"
    return json.loads(path.read_text(encoding="utf-8"))["threshold_overrides"]


def _environment(runtime_root: Path) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    return env


def _verify_host_parity(
    native_build: Path,
    model_dir: Path,
    prompt: str,
    seed: int,
    num_steps: int,
    tmp_path: Path,
) -> list[dict]:
    """Verify native C++ tokenizer, DDIM scheduler and CPU RNG match transformers/diffusers."""
    import torch
    from diffusers import CogVideoXDDIMScheduler
    from transformers import AutoTokenizer

    from families.cogvideo.checkpoint import load_checkpoint
    from families.cogvideo.tokenizer_asset import tokenizer_json

    ckpt = load_checkpoint(model_dir)
    text_len = ckpt.transformer.max_text_seq_length
    host_bin = native_build / f"test_{FAMILY}_host"
    assert host_bin.is_file(), f"missing native host test binary: {host_bin}"

    # 1. Tokenizer parity against the checkpoint's T5Tokenizer
    tok_bytes = tokenizer_json(model_dir, vocab_limit=ckpt.text_encoder.vocab_size)
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_bytes(tok_bytes)
    ref_tok = AutoTokenizer.from_pretrained(model_dir / "tokenizer", local_files_only=True)
    test_prompts = [
        prompt,
        "",
        "  leading   spaces\tand\nnewlines  ",
        "Café — 100% pure! <extra_id_0> hello </s> world",
        "hello   <extra_id_0>   <extra_id_1>   world",
        "hello\u2581world",
        "word " * 300,
    ]
    cases_path = tmp_path / "tok_cases.jsonl"
    with cases_path.open("w", encoding="utf-8") as handle:
        for text in test_prompts:
            ids = ref_tok(
                text,
                padding="max_length",
                max_length=text_len,
                truncation=True,
                add_special_tokens=True,
            ).input_ids
            handle.write(json.dumps({"prompt": text, "length": text_len, "ids": ids}) + "\n")
    subprocess.run(
        [str(host_bin), "--tokenize", str(tok_path), str(cases_path)],
        check=True,
        capture_output=True,
        text=True,
    )

    # 2. Scheduler parity against CogVideoXDDIMScheduler (5 probed step counts + full alphas_cumprod)
    sched_cfg = json.loads((model_dir / "scheduler" / "scheduler_config.json").read_text(encoding="utf-8"))
    ref_sched = CogVideoXDDIMScheduler.from_pretrained(
        model_dir / "scheduler", local_files_only=True
    )
    probe_step_counts = (num_steps, 48, 37, 1, int(sched_cfg["num_train_timesteps"]))
    ts_mismatches = 0
    alpha_err = 0.0
    ref_ts: list[int] = []
    for probe_steps in probe_step_counts:
        ref_sched.set_timesteps(probe_steps)
        cur_ref_ts = ref_sched.timesteps.tolist()
        if probe_steps == num_steps:
            ref_ts = cur_ref_ts
        sched_res = json.loads(
            subprocess.run(
                [
                    str(host_bin),
                    "--scheduler",
                    str(probe_steps),
                    str(sched_cfg["num_train_timesteps"]),
                    repr(float(sched_cfg["beta_start"])),
                    repr(float(sched_cfg["beta_end"])),
                    repr(float(sched_cfg["snr_shift_scale"])),
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
        if len(sched_res["timesteps"]) != len(cur_ref_ts):
            ts_mismatches += abs(len(sched_res["timesteps"]) - len(cur_ref_ts)) + 1
        else:
            ts_mismatches += sum(
                a != b for a, b in zip(sched_res["timesteps"], cur_ref_ts, strict=True)
            )
        if probe_steps == num_steps:
            native_alphas = np.array(sched_res["alphas_cumprod"], dtype=np.float64)
            ref_alphas = ref_sched.alphas_cumprod.numpy().astype(np.float64)
            assert native_alphas.shape == ref_alphas.shape
            assert np.isfinite(native_alphas).all()
            alpha_err = float(np.max(np.abs(native_alphas - ref_alphas)))
    assert ts_mismatches == 0
    assert alpha_err <= 1e-12

    # 3. RNG parity against torch.Generator("cpu") (aligned and non-multiple-of-16 tail branch)
    def _check_rng(count: int) -> float:
        native_noise = np.array(
            json.loads(
                subprocess.run(
                    [str(host_bin), "--normal", str(seed), str(count)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
            ),
            dtype=np.float32,
        )
        ref_noise = torch.randn((count,), generator=torch.Generator("cpu").manual_seed(seed)).numpy()
        err = float(np.max(np.abs(native_noise - ref_noise)))
        assert err <= 1e-5
        return err

    rng_err = _check_rng(64)
    rng_tail_err = _check_rng(37)

    # 4. Timestep embedding parity across the case's trailing timesteps
    from diffusers.models.embeddings import get_timestep_embedding

    tr_cfg = json.loads((model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
    inner_dim = int(tr_cfg["num_attention_heads"]) * int(tr_cfg["attention_head_dim"])
    temb_max_err = 0.0
    for step_t in ref_ts:
        native_temb = np.array(
            json.loads(
                subprocess.run(
                    [str(host_bin), "--temb", str(int(step_t)), str(inner_dim)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
            ),
            dtype=np.float32,
        )
        ref_temb = get_timestep_embedding(
            torch.tensor([int(step_t)], dtype=torch.long),
            inner_dim,
            flip_sin_to_cos=True,
            downscale_freq_shift=0,
        ).numpy()[0]
        assert native_temb.shape == ref_temb.shape
        assert np.isfinite(native_temb).all(), f"non-finite timestep embedding at t={step_t}"
        probe_err = float(np.max(np.abs(native_temb - ref_temb)))
        assert np.isfinite(probe_err)
        temb_max_err = max(temb_max_err, probe_err)
    assert temb_max_err <= 1e-4

    return [
        _check_row(
            "tokenizer_exact_prompts",
            "T5 tokenizer exact-match prompts vs transformers",
            "independent_reference",
            float(len(test_prompts)),
            "==",
            float(len(test_prompts)),
        ),
        _check_row(
            "scheduler_timestep_mismatches",
            f"DDIM trailing timestep mismatches vs diffusers (steps={list(probe_step_counts)})",
            "independent_reference",
            float(ts_mismatches),
            "==",
            0.0,
        ),
        _check_row(
            "scheduler_alphas_cumprod_max_err",
            f"DDIM full alphas_cumprod ({sched_cfg['num_train_timesteps']} values) max abs error vs diffusers",
            "independent_reference",
            alpha_err,
            "<=",
            1e-12,
        ),
        _check_row(
            "rng_normal_max_err",
            "Torch CPU normal RNG max abs error vs PyTorch (aligned 64)",
            "independent_reference",
            rng_err,
            "<=",
            1e-5,
        ),
        _check_row(
            "rng_normal_tail_max_err",
            "Torch CPU normal RNG max abs error vs PyTorch (tail 37)",
            "independent_reference",
            rng_tail_err,
            "<=",
            1e-5,
        ),
        _check_row(
            "timestep_embedding_max_err",
            "Sinusoidal timestep embedding max abs error vs diffusers",
            "independent_reference",
            temb_max_err,
            "<=",
            1e-4,
        ),
    ]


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
    completed = subprocess.run(
        args,
        check=True,
        capture_output=True,
        text=True,
        env=_environment(runtime_root),
        timeout=3600,
    )
    payloads = [line for line in completed.stdout.splitlines() if line.startswith("{")]
    assert len(payloads) == 1, f"generate-video printed no single result: {completed.stdout[-500:]}"
    payload = json.loads(payloads[0])
    frames = np.stack(
        [np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8) for path in payload["frames"]]
    )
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
        completed = subprocess.run(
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
            check=True,
            capture_output=True,
            text=True,
            env=_environment(runtime_root),
            timeout=3600,
        )
        payloads = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        assert len(payloads) == 1, f"the {language} SDK consumer must print one result"
        payload = json.loads(payloads[0])
        assert payload["task"] == "text_to_video"
        values = np.fromfile(output, dtype=np.float32)
        frames[language] = values.reshape(
            payload["frames"], payload["height"], payload["width"], 3
        )
    return frames


def _official(model_dir: Path, manifest: dict, case: dict) -> np.ndarray:
    import torch
    from diffusers import CogVideoXPipeline

    matmul = torch.get_float32_matmul_precision()
    cudnn = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        precision = str(manifest["precision"])
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
        pipeline = CogVideoXPipeline.from_pretrained(
            str(model_dir), torch_dtype=dtype, local_files_only=True
        )
        pipeline.to("cuda")
        pipeline.set_progress_bar_config(disable=True)
        height = int(manifest["image_height"])
        width = int(manifest["image_width"])
        num_frames = int(manifest["video_num_frames"])
        latent_shape = (
            1,
            (num_frames - 1) // pipeline.vae_scale_factor_temporal + 1,
            pipeline.transformer.config.in_channels,
            height // pipeline.vae_scale_factor_spatial,
            width // pipeline.vae_scale_factor_spatial,
        )
        # Draw in FP32 on CPU and cast to pipeline dtype so initial latents match native exactly.
        latents = torch.randn(
            latent_shape,
            generator=torch.Generator("cpu").manual_seed(int(case["seed"])),
            dtype=torch.float32,
        ).to(dtype)
        with torch.no_grad():
            output = pipeline(
                prompt=str(case["prompt"]),
                negative_prompt=str(case.get("negative_prompt", "")),
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=int(case["num_steps"]),
                guidance_scale=float(case["guidance_scale"]),
                latents=latents,
                output_type="np",
            ).frames[0]
        del pipeline
        torch.cuda.empty_cache()
    finally:
        torch.set_float32_matmul_precision(matmul)
        torch.backends.cudnn.allow_tf32 = cudnn
    return np.asarray(output, dtype=np.float32)


def _quantize(frames: np.ndarray) -> np.ndarray:
    assert np.isfinite(frames).all(), "frames must be finite before quantization"
    values = np.clip(frames.astype(np.float32), np.float32(0.0), np.float32(1.0))
    return (values * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)


def _psnr(left: np.ndarray, right: np.ndarray) -> float:
    assert left.shape == right.shape, f"frame shapes differ: {left.shape} vs {right.shape}"
    mse = float(np.mean((left.astype(np.float64) - right.astype(np.float64)) ** 2))
    return 99.0 if mse == 0.0 else 10.0 * float(np.log10(255.0**2 / mse))


def _frame_psnrs(native: np.ndarray, reference: np.ndarray) -> list[float]:
    assert native.shape == reference.shape, f"clip shapes differ: {native.shape} vs {reference.shape}"
    return [_psnr(left, right) for left, right in zip(native, reference, strict=True)]


def _check_row(
    name: str, label: str, scope: str, actual: float, operator: str, expected: float
) -> dict:
    actual, expected = float(actual), float(expected)
    if operator == ">=":
        passed = actual >= expected
    elif operator == "<=":
        passed = actual <= expected
    elif operator == "==":
        passed = actual == expected
    else:
        raise ValueError(f"unsupported operator {operator!r}")
    return {
        "name": name,
        "label": label,
        "scope": scope,
        "actual": actual,
        "operator": operator,
        "expected": expected,
        "passed": passed,
    }


def _animation(frames: np.ndarray, fps: float, path: Path) -> Path | None:
    if not evidence_enabled():
        return None
    from PIL import Image

    try:
        first, *rest = (Image.fromarray(frame) for frame in frames)
        first.save(path, save_all=True, append_images=rest, duration=round(1000.0 / fps), loop=0)
    except (OSError, ValueError) as error:
        record_evidence("attachment_error", {"attachment": path.name, "error": str(error)})
        return None
    return path


def test_e2e(case_name: str, tmp_path: Path, request) -> None:
    if case_name == UNMATCHED_TESTCASES:
        _require_collected_testcases(request.config, request.session.items)
    _, manifest, case = CASES[case_name]
    assert manifest["trust_remote_code"] is False
    thresholds = _thresholds(case_name)
    binary, runtime_root, native_build = _runtime()
    model_dir = _model_dir(manifest)
    bundle = tmp_path / manifest["bundle"]
    num_frames = int(manifest["video_num_frames"])
    height = int(manifest["image_height"])
    width = int(manifest["image_width"])
    shape = (num_frames, height, width, 3)
    fps = float(case.get("fps", DEFAULT_FPS))
    precision = str(manifest["precision"])

    record_evidence(
        "inputs",
        {
            "manifest": manifest,
            "case": case,
            "prompt": str(case["prompt"]),
            "negative_prompt": str(case.get("negative_prompt", "")),
            "seed": int(case["seed"]),
            "num_steps": int(case["num_steps"]),
            "guidance_scale": float(case["guidance_scale"]),
            "num_frames": num_frames,
            "fps": fps,
            "height": height,
            "width": width,
        },
    )
    record_evidence("thresholds", thresholds)

    host_checks = _verify_host_parity(
        native_build,
        model_dir,
        str(case["prompt"]),
        int(case["seed"]),
        int(case["num_steps"]),
        tmp_path,
    )

    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
    with evidence_stage("native"):
        native, payload = _native_cli(binary, runtime_root, bundle, case, tmp_path / "native")
    print(f"{FAMILY} {case_name}: native generation {payload['inference_ms']:.0f} ms")

    native_video = _animation(native, fps, tmp_path / f"native-{precision}.gif")
    record_evidence(
        "native",
        {
            "shape": list(native.shape),
            "inference_ms": payload["inference_ms"],
            "timestamps_seconds": payload["timestamps_seconds"],
        },
    )
    record_evidence(
        "views",
        [
            {
                "title": "Sample 0 / native",
                "video": native_video,
                "caption": f"Native {precision.upper()} bundle, {num_frames} frames at {fps:g} fps",
            }
        ],
    )
    assert native.shape == shape
    assert payload["conditioned_prefix_frames"] == 0
    assert payload["timestamps_seconds"] == pytest.approx([i / fps for i in range(num_frames)])

    # Public C and C++ SDK consumers must match the CLI frames exactly.
    sdk = _sdk_frames(native_build, runtime_root, bundle, case, tmp_path)
    for language, raw_frames in sdk.items():
        quantized = _quantize(raw_frames)
        assert np.array_equal(quantized, native), f"{language} SDK consumer differs from CLI output"

    with evidence_stage("reference"):
        reference = _quantize(_official(model_dir, manifest, case))
    assert reference.shape == shape

    psnrs = _frame_psnrs(native, reference)
    mean_psnr = float(np.mean(psnrs))
    min_psnr = float(np.min(psnrs))
    print(
        f"{FAMILY} {case_name}: mean_psnr={mean_psnr:.2f} dB, min_psnr={min_psnr:.2f} dB "
        f"(thresholds: mean>={thresholds['mean_psnr_min']}, min>={thresholds['min_psnr_min']})"
    )

    checks = [
        *host_checks,
        _check_row(
            "mean_psnr",
            "Mean frame PSNR vs official CogVideoXPipeline (dB)",
            "independent_reference",
            mean_psnr,
            ">=",
            thresholds["mean_psnr_min"],
        ),
        _check_row(
            "min_psnr",
            "Minimum frame PSNR vs official CogVideoXPipeline (dB)",
            "independent_reference",
            min_psnr,
            ">=",
            thresholds["min_psnr_min"],
        ),
    ]
    ref_video = _animation(reference, fps, tmp_path / f"official-{precision}.gif")
    record_evidence(
        "reference",
        {
            "source": f"official diffusers CogVideoXPipeline ({precision.upper()}), TF32 off, "
            "same prompt, seed and initial latents",
            "mean_psnr": mean_psnr,
            "min_psnr": min_psnr,
        },
    )
    record_evidence(
        "views",
        [
            {
                "title": "Sample 0 / reference",
                "video": ref_video,
                "caption": f"Official CogVideoXPipeline, {precision.upper()}",
            }
        ],
    )
    record_evidence(
        "reference_comparison",
        {
            "label": f"Native {precision.upper()} video vs official CogVideoXPipeline ({precision.upper()})",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_video,
            "reference": ref_video,
            "checks": checks,
        },
    )

    # Calibrated on GB300 (n=2 healthy prompts: 33.00/29.82 dB and 22.36/21.40 dB mean/min;
    # n=2 negative controls: wrong seed 13.97/13.30 dB, wrong prompt 2.65/2.49 dB).
    # Localized defects (dropped VAE causal-conv cache carry, FP16 T5 wo/GEGLU overflow,
    # FP16 GroupNorm/GELU/residual overflow, wide-head attention decomposition) are gated
    # structurally and numerically in test_component_parity.py at <=5e-5 (FP32) / <=2e-2 (FP16).
    assert mean_psnr >= thresholds["mean_psnr_min"], (
        f"mean PSNR {mean_psnr:.2f} dB < {thresholds['mean_psnr_min']} dB"
    )
    assert min_psnr >= thresholds["min_psnr_min"], (
        f"min PSNR {min_psnr:.2f} dB < {thresholds['min_psnr_min']} dB"
    )
