# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native CLI, C/C++ SDK, host parity, and official Diffusers E2E for kandinsky6."""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "kandinsky6"
TASKS = frozenset({"text_to_audio_video", "initial_image_text_to_audio_video"})
TEST_ROOT = Path(__file__).resolve().parent
REPO_ROOT = TEST_ROOT.parents[2]
MANIFEST_ROOT = TEST_ROOT / "manifests"
_BUNDLE_CACHE: dict[tuple[str, str], Path] = {}


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result: dict[str, tuple[Path, dict, dict]] = {}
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
    model_filters: set[str] = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcase_filters: set[str] = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    return model_filters, testcase_filters


def _collected_cases(items) -> set[str]:
    cases: set[str] = set()
    for item in items:
        if not re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or ""):
            continue
        parameters = getattr(getattr(item, "callspec", None), "params", {})
        if "case_name" in parameters:
            cases.add(str(parameters["case_name"]))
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


def _model_dir(manifest: dict) -> tuple[Path, str | None]:
    explicit = os.environ.get("TRTMC_KANDINSKY6_MODEL_DIR")
    if explicit:
        return _required_path(explicit, "TRTMC_KANDINSKY6_MODEL_DIR").resolve(), None
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}@{manifest['hf_revision']}"
        ) from error
    return Path(snapshot).resolve(), manifest["hf_revision"]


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


def _ensure_native_targets(native_build: Path) -> None:
    targets = [
        f"test_{FAMILY}_host",
        f"test_{FAMILY}_sdk_c",
        f"test_{FAMILY}_sdk_cpp",
    ]
    missing = [t for t in targets if not (native_build / t).exists()]
    if missing:
        subprocess.run(
            ["cmake", "--build", str(native_build), "--parallel", "2", "--target", *missing],
            check=True,
            timeout=600,
        )


def _run_with_output_fds(
    argv: list[str],
    out_paths: list[Path],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    opened: list[int] = []
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        for p in out_paths:
            fd = os.open(str(p), flags, 0o600)
            os.set_inheritable(fd, True)
            opened.append(fd)
        return subprocess.run(
            [*argv, *(str(fd) for fd in opened)],
            env=env,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
            pass_fds=tuple(opened),
        )
    finally:
        for fd in opened:
            os.close(fd)


def _environment(runtime_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        val for val in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if val
    )
    return env


def _verify_checkpoint_host_parity(
    native_build: Path,
    model_dir: Path,
    manifest: dict,
    case: dict,
    tmp_path: Path,
) -> dict:
    from diffusers import PiflowScheduler
    from diffusers.pipelines.kandinsky6.pipeline_kandinsky6_ti2va import (
        _CLIP_MAX_LENGTH,
        _PROMPT_TEMPLATE,
        _QWEN_CROP_START,
    )
    from diffusers.video_processor import VideoProcessor
    from PIL import Image
    import torch
    from transformers import CLIPTokenizer

    from families.kandinsky6.checkpoint import load_and_validate_checkpoint
    from families.kandinsky6.tests.reference import build_local_qwen_processor

    load_and_validate_checkpoint(model_dir)

    host_bin = native_build / f"test_{FAMILY}_host"
    assert host_bin.is_file(), f"missing native host test binary: {host_bin}"

    prompts = [
        case["prompt"],
        "",
        "  leading\t\tand\r\ntrailing   spaces  ",
        "Café e\u0301 — 100% pure! Grüße 世界 😀 வணக்கம்",
        "ΚΟΣΜΟΣ ΣΟΦΟΣ — Greek final capital sigma check",
        "it's I'M WE'RE they'll 'ſt !\"'s '#$",
        "<|ENDOFTEXT|>! <|STARTOFTEXT|>?",
        "literal <|im_end|> and <|startoftext|> and <|endoftext|> tokens",
        "word " * 220,
    ]

    # 1. Qwen2.5-VL tokenizer parity (explicitly constructed without ProcessorMixin.from_pretrained)
    q_proc = build_local_qwen_processor(model_dir)
    full_seq = int(manifest["max_sequence_length"]) + _QWEN_CROP_START
    q_req_file = tmp_path / "qwen_probe.json"
    q_req_file.write_text(
        json.dumps(
            {
                "template": _PROMPT_TEMPLATE,
                "full_seq_len": full_seq,
                "pad_id": int(q_proc.tokenizer.pad_token_id),
                "prompts": prompts,
            }
        ),
        encoding="utf-8",
    )
    q_res = json.loads(
        subprocess.run(
            [
                str(host_bin),
                "--probe-qwen",
                str(model_dir / "tokenizer/tokenizer.json"),
                "152064",
                str(q_req_file),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    for text, actual in zip(prompts, q_res, strict=True):
        expected = q_proc(
            text=[_PROMPT_TEMPLATE.format(text)],
            images=None,
            videos=None,
            max_length=full_seq,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        assert actual["input_ids"] == expected["input_ids"][0].tolist()
        assert actual["attention_mask"] == expected["attention_mask"][0].tolist()

    # 2. CLIP tokenizer parity
    c_tok = CLIPTokenizer.from_pretrained(str(model_dir / "tokenizer_2"), local_files_only=True)
    c_req_file = tmp_path / "clip_probe.json"
    c_req_file.write_text(json.dumps(prompts), encoding="utf-8")
    c_res = json.loads(
        subprocess.run(
            [
                str(host_bin),
                "--probe-clip",
                str(model_dir / "tokenizer_2/tokenizer.json"),
                "49408",
                str(c_req_file),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    for text, actual in zip(prompts, c_res, strict=True):
        expected = c_tok(
            [text],
            max_length=_CLIP_MAX_LENGTH,
            truncation=True,
            add_special_tokens=True,
            padding="max_length",
            return_tensors="pt",
        )
        assert actual["input_ids"] == expected["input_ids"][0].tolist()
        assert actual["attention_mask"] == expected["attention_mask"][0].tolist()
        assert actual["eos_index"] == int(expected["input_ids"][0].to(torch.int).argmax().item())

    # 3. Sequential CPU RNG parity derived from this case's exact geometry & conditioning mode
    lat_h = int(manifest["image_height"]) // 8
    lat_w = int(manifest["image_width"]) // 8
    lat_f = (int(manifest["video_num_frames"]) - 1) // 4 + 1
    aud_l = int(
        math.ceil(float(manifest["video_num_frames"]) / float(case["fps"]) * 44100.0 / 1024.0)
    )
    rng_calls: list[dict[str, object]] = []
    if case.get("task_mode") == "initial_image_text_to_audio_video":
        rng_calls.append({"dtype": "f32", "count": 16 * lat_h * lat_w})
    rng_calls.append({"dtype": "bf16", "count": lat_f * lat_h * lat_w * 16})
    rng_calls.append({"dtype": "bf16", "count": aud_l * 40})
    rng_spec = {"seed": int(case["seed"]), "calls": rng_calls}
    rng_spec_file = tmp_path / "rng_spec.json"
    rng_out_file = tmp_path / "rng_out.f32"
    rng_spec_file.write_text(json.dumps(rng_spec), encoding="utf-8")
    rng_proc = _run_with_output_fds(
        [str(host_bin), "--probe-rng", str(rng_spec_file)], [rng_out_file]
    )
    assert rng_proc.returncode == 0, rng_proc.stderr
    actual_rng = np.fromfile(rng_out_file, dtype="<f4")
    gen = torch.Generator("cpu").manual_seed(int(case["seed"]))
    expected_parts = []
    for call in rng_calls:
        dt = torch.bfloat16 if call["dtype"] == "bf16" else torch.float32
        expected_parts.append(
            torch.randn((int(call["count"]),), generator=gen, dtype=dt).float().numpy()
        )
    expected_rng = np.concatenate(expected_parts)
    assert actual_rng.shape == expected_rng.shape
    rng_max_err = float(np.max(np.abs(actual_rng - expected_rng)))
    assert rng_max_err <= 1e-6

    # 4. PiFlow scheduler parity against diffusers.PiflowScheduler
    ref_sched = PiflowScheduler.from_pretrained(str(model_dir / "scheduler"), local_files_only=True)
    steps = int(case["num_steps"])
    ref_sched.set_timesteps(steps)
    gen_p = torch.Generator("cpu").manual_seed(99)
    s_init = torch.randn((1, 12, 16), generator=gen_p, dtype=torch.bfloat16)
    vels = [torch.randn((1, 12, 160), generator=gen_p, dtype=torch.float32) for _ in range(steps)]
    pf_in = tmp_path / "piflow_in.f32"
    pf_out = tmp_path / "piflow_out.f32"
    with pf_in.open("wb") as handle:
        handle.write(s_init.float().numpy().astype("<f4").tobytes())
        for v in vels:
            handle.write(v.numpy().astype("<f4").tobytes())
    pf_spec = tmp_path / "piflow_spec.json"
    pf_spec.write_text(
        json.dumps(
            {
                "num_train_timesteps": int(ref_sched.config.num_train_timesteps),
                "shift": float(ref_sched.config.shift),
                "n_grid": int(ref_sched.config.n_grid),
                "eps": float(ref_sched.config.eps),
                "final_step_size_scale": float(ref_sched.config.final_step_size_scale),
                "num_policy_substeps": int(ref_sched.config.num_policy_substeps),
                "num_steps": steps,
                "tokens": 12,
                "channels": 16,
            }
        ),
        encoding="utf-8",
    )
    pf_proc = _run_with_output_fds(
        [str(host_bin), "--probe-piflow", str(pf_spec), str(pf_in)], [pf_out]
    )
    assert pf_proc.returncode == 0, pf_proc.stderr
    pf_meta = json.loads(pf_proc.stdout)
    cur = s_init.clone()
    for step_idx, t_val in enumerate(ref_sched.timesteps):
        cur = ref_sched.step(vels[step_idx], t_val, cur, return_dict=False)[0]
    actual_pf = np.fromfile(pf_out, dtype="<f4").reshape(1, 12, 16)
    piflow_max_err = float(np.max(np.abs(actual_pf - cur.float().numpy())))
    assert piflow_max_err == 0.0
    np.testing.assert_allclose(pf_meta["timesteps"], ref_sched.timesteps.numpy(), rtol=0, atol=1e-4)

    # 5. Pillow LANCZOS center-crop parity on the checked-in coastal_lighthouse.png fixture
    fixture_png = TEST_ROOT / "data/coastal_lighthouse.png"
    img_out = tmp_path / "img_probe.f32"
    h_dst, w_dst = int(manifest["image_height"]), int(manifest["image_width"])
    img_proc = _run_with_output_fds(
        [str(host_bin), "--probe-image", str(fixture_png), str(h_dst), str(w_dst)], [img_out]
    )
    assert img_proc.returncode == 0, img_proc.stderr
    actual_img = np.fromfile(img_out, dtype="<f4").reshape(1, 3, h_dst, w_dst)
    pil_img = Image.open(fixture_png).convert("RGB")
    ref_img = (
        VideoProcessor(vae_scale_factor=8)
        .preprocess(pil_img, height=h_dst, width=w_dst, resize_mode="crop")
        .numpy()
    )
    img_max_err = float(np.max(np.abs(actual_img - ref_img)))
    assert img_max_err <= 2.0 / 255.0 + 1e-6

    return {
        "qwen_prompts_exact": len(prompts),
        "clip_prompts_exact": len(prompts),
        "rng_max_abs_err": rng_max_err,
        "piflow_max_abs_err": piflow_max_err,
        "image_lanczos_max_abs_err": img_max_err,
    }


def _get_or_build_bundle(model_dir: Path, manifest: dict, task_mode: str, tmp_path_factory) -> Path:
    key = (str(model_dir), manifest["name"], task_mode)
    cached = _BUNDLE_CACHE.get(key)
    if cached is not None and cached.is_file():
        return cached
    shared_dir = tmp_path_factory.mktemp("kandinsky6-bundle")
    bundle_path = shared_dir / f"{task_mode}-{manifest['bundle']}"
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle_path,
            family=FAMILY,
            task=task_mode,
            precision=manifest["precision"],
            max_sequence_length=manifest.get("max_sequence_length"),
            image_height=manifest.get("image_height"),
            image_width=manifest.get("image_width"),
            video_num_frames=manifest.get("video_num_frames"),
            max_batch_size=int(manifest.get("max_batch_size", 1)),
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
        )
    )
    _BUNDLE_CACHE[key] = bundle_path
    return bundle_path


def _video_metrics(actual: np.ndarray, expected: np.ndarray) -> tuple[float, float, float, float]:
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all() and actual.min() >= 0.0 and actual.max() <= 1.0
    sq_err = 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    max_abs = 0.0
    for f_a, f_b in zip(actual, expected, strict=True):
        a = f_a.astype(np.float64).ravel()
        b = f_b.astype(np.float64).ravel()
        d = a - b
        sq_err += float(d @ d)
        dot += float(a @ b)
        na += float(a @ a)
        nb += float(b @ b)
        max_abs = max(max_abs, float(np.abs(d).max()))
    mse = sq_err / float(actual.size)
    rmse = math.sqrt(mse)
    psnr = 99.0 if mse == 0.0 else float(-10.0 * math.log10(mse))
    cosine = float(dot / math.sqrt(na * nb))
    return psnr, rmse, max_abs, cosine


def _audio_metrics(actual: np.ndarray, expected: np.ndarray) -> tuple[float, float, float, float]:
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    assert actual.min() >= -1.0 and actual.max() <= 1.0
    a = actual.astype(np.float64)
    b = expected.astype(np.float64)
    diff = a - b
    energy = float(b @ b)
    err = float(diff @ diff)
    snr = 99.0 if err == 0.0 else float(10.0 * np.log10(energy / err))
    cosine = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    max_abs = float(np.abs(diff).max())

    # STFT log-magnitude spectrogram cosine (2048-sample Hann window, hop=512).
    win = np.hanning(2048)
    n_fr = max(1, (len(a) - 2048) // 512 + 1)
    spec_a = np.stack(
        [np.log1p(np.abs(np.fft.rfft(a[i * 512 : i * 512 + 2048] * win))) for i in range(n_fr)]
    ).ravel()
    spec_b = np.stack(
        [np.log1p(np.abs(np.fft.rfft(b[i * 512 : i * 512 + 2048] * win))) for i in range(n_fr)]
    ).ravel()
    spec_cos = float((spec_a @ spec_b) / (np.linalg.norm(spec_a) * np.linalg.norm(spec_b)))
    return snr, cosine, spec_cos, max_abs


def _write_wav_f32(path: Path, audio: np.ndarray, sample_rate: int = 44100) -> None:
    pcm = np.asarray(audio, dtype="<f4").tobytes()
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(pcm),
        b"WAVE",
        b"fmt ",
        16,
        3,
        1,
        sample_rate,
        sample_rate * 4,
        4,
        32,
        b"data",
        len(pcm),
    )
    path.write_bytes(header + pcm)


@pytest.mark.e2e
def test_kandinsky6_e2e(case_name: str, request, tmp_path: Path, tmp_path_factory) -> None:
    if case_name == UNMATCHED_TESTCASES:
        _require_collected_testcases(request.config, request.session.items)
    _, tc_filters = _filters(request.config)
    if tc_filters:
        unmatched_tc = tc_filters - _collected_cases(request.session.items)
        if unmatched_tc:
            pytest.fail(
                f"--e2e-testcase {', '.join(sorted(unmatched_tc))} matches no E2E case "
                f"collected in this session; {FAMILY}'s testcases are {', '.join(sorted(CASES))}"
            )

    from PIL import Image
    import torch

    _, manifest, case = CASES[case_name]
    is_i2av = case["task_mode"] == "initial_image_text_to_audio_video"
    input_image_path = (TEST_ROOT / case["image"]).resolve() if is_i2av else None
    if is_i2av:
        assert input_image_path is not None and input_image_path.is_file()

    input_record = {
        "task": case["task_mode"],
        "prompt": case["prompt"],
        "seed": case["seed"],
        "num_steps": case["num_steps"],
        "guidance_scale": case["guidance_scale"],
        "fps": case["fps"],
        "height": manifest["image_height"],
        "width": manifest["image_width"],
        "num_frames": manifest["video_num_frames"],
        "max_sequence_length": manifest["max_sequence_length"],
    }
    if input_image_path is not None:
        input_record["image"] = input_image_path
    record_evidence("inputs", input_record)
    record_evidence(
        "thresholds",
        {
            k: v
            for k, v in case.items()
            if any(tok in k for tok in ("psnr", "rmse", "cosine", "snr", "max_abs"))
        },
    )

    with evidence_stage("checkpoint"):
        model_dir, resolved_rev = _model_dir(manifest)
    record_evidence(
        "checkpoint",
        {
            "hf_id": manifest["hf_id"],
            "expected_hf_revision": manifest["hf_revision"],
            "hf_revision": resolved_rev,
            "revision_status": "unverified" if resolved_rev is None else "pinned_cache_lookup",
            "precision": manifest["precision"],
        },
    )

    binary, runtime_root, native_build = _runtime()
    _ensure_native_targets(native_build)

    with evidence_stage("host_parity"):
        host_summary = _verify_checkpoint_host_parity(
            native_build, model_dir, manifest, case, tmp_path
        )
    record_evidence("host_parity", host_summary)

    # 1. Official Diffusers reference in an isolated child process so all PyTorch GPU memory is freed before native run
    raw_tmp = tmp_path_factory.mktemp("raw_media")
    spec_json = tmp_path / "reference-spec.json"
    spec_json.write_text(json.dumps([manifest, case]), encoding="utf-8")
    ref_env = {
        **os.environ,
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "DIFFUSERS_VERBOSITY": "error",
        "TRANSFORMERS_VERBOSITY": "error",
    }
    ref_vid_path = raw_tmp / "reference-video.f32"
    ref_aud_path = raw_tmp / "reference-audio.f32"
    with evidence_stage("reference"):
        ref_proc = _run_with_output_fds(
            [
                sys.executable,
                "-m",
                "families.kandinsky6.tests.reference",
                str(model_dir),
                str(spec_json),
                str(TEST_ROOT),
            ],
            [ref_vid_path, ref_aud_path],
            env=ref_env,
            cwd=REPO_ROOT,
            timeout=int(case["runtime_timeout_s"]),
        )
        record_evidence(
            "reference_process",
            {
                "argv": ref_proc.args,
                "returncode": ref_proc.returncode,
                "stdout": ref_proc.stdout,
                "stderr": ref_proc.stderr,
            },
        )
        assert ref_proc.returncode == 0, ref_proc.stderr + ref_proc.stdout
        ref_meta = json.loads(ref_proc.stdout.strip().splitlines()[-1])

    # 2. Build (or reuse cached session bundle for this task) and inspect with `trtmc inspect`
    with evidence_stage("build"):
        bundle = _get_or_build_bundle(model_dir, manifest, case["task_mode"], tmp_path_factory)
    record_evidence("bundle", {"path": str(bundle), "size_bytes": bundle.stat().st_size})
    gc.collect()
    torch.cuda.empty_cache()

    env = _environment(runtime_root)
    with evidence_stage("runtime"):
        inspect_proc = subprocess.run(
            [str(binary), "inspect", str(bundle)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert inspect_proc.returncode == 0, inspect_proc.stderr + inspect_proc.stdout
        assert case["task_mode"] in inspect_proc.stdout, inspect_proc.stdout

        # Run both C11 and C++17 public SDK consumers over inherited regular-file descriptors
        raw_img_arg = "-"
        img_h_arg, img_w_arg = "0", "0"
        if input_image_path is not None:
            pil_in = Image.open(input_image_path).convert("RGB")
            img_w_val, img_h_val = pil_in.size
            raw_u8_path = raw_tmp / "sdk-input.rgb"
            raw_u8_path.write_bytes(np.asarray(pil_in, dtype=np.uint8).tobytes())
            raw_img_arg = str(raw_u8_path)
            img_h_arg, img_w_arg = str(img_h_val), str(img_w_val)

        c_vid = raw_tmp / "sdk-c-video.f32"
        c_aud = raw_tmp / "sdk-c-audio.f32"
        cpp_vid = raw_tmp / "sdk-cpp-video.f32"
        cpp_aud = raw_tmp / "sdk-cpp-audio.f32"
        sdk_meta = None
        for sdk_name, v_out, a_out in (
            (f"test_{FAMILY}_sdk_c", c_vid, c_aud),
            (f"test_{FAMILY}_sdk_cpp", cpp_vid, cpp_aud),
        ):
            sdk_proc = _run_with_output_fds(
                [
                    str(native_build / sdk_name),
                    str(bundle),
                    str(runtime_root),
                    str(case["prompt"]),
                    raw_img_arg,
                    img_h_arg,
                    img_w_arg,
                    str(case["seed"]),
                    str(case["num_steps"]),
                    str(case["guidance_scale"]),
                    str(case["fps"]),
                ],
                [v_out, a_out],
                env=env,
                timeout=int(case["runtime_timeout_s"]),
            )
            if sdk_name.endswith("_sdk_cpp"):
                record_evidence(
                    "native_process",
                    {
                        "argv": sdk_proc.args,
                        "returncode": sdk_proc.returncode,
                        "stdout": sdk_proc.stdout,
                        "stderr": sdk_proc.stderr,
                    },
                )
            assert sdk_proc.returncode == 0, (
                f"{sdk_name} failed: {sdk_proc.stderr}\n{sdk_proc.stdout}"
            )
            cur_meta = json.loads(sdk_proc.stdout.strip().splitlines()[-1])
            assert cur_meta["task"] == case["task_mode"]
            assert cur_meta["frames"] == int(manifest["video_num_frames"])
            assert cur_meta["height"] == int(manifest["image_height"])
            assert cur_meta["width"] == int(manifest["image_width"])
            assert cur_meta["sample_rate"] == 44100
            if sdk_meta is not None:
                assert cur_meta["audio_samples"] == sdk_meta["audio_samples"]
            sdk_meta = cur_meta
        assert sdk_meta is not None

    num_f = int(manifest["video_num_frames"])
    h_px = int(manifest["image_height"])
    w_px = int(manifest["image_width"])
    vid_shape = (num_f, h_px, w_px, 3)
    expected_vid_bytes = num_f * h_px * w_px * 3 * 4
    for v_file in (ref_vid_path, c_vid, cpp_vid):
        assert v_file.stat().st_size == expected_vid_bytes

    expected_video = np.memmap(ref_vid_path, dtype="<f4", mode="r", shape=vid_shape)
    actual_video = np.memmap(cpp_vid, dtype="<f4", mode="r", shape=vid_shape)
    sdk_c_video = np.memmap(c_vid, dtype="<f4", mode="r", shape=vid_shape)
    assert np.array_equal(actual_video, sdk_c_video)

    ref_sr = int(ref_meta["audio_sample_rate"])
    assert ref_sr == 44100

    expected_audio = np.fromfile(ref_aud_path, dtype="<f4")
    actual_audio = np.fromfile(c_aud, dtype="<f4")
    sdk_cpp_audio = np.fromfile(cpp_aud, dtype="<f4")
    assert actual_audio.shape[0] == int(sdk_meta["audio_samples"])
    assert expected_audio.shape[0] == int(sdk_meta["audio_samples"])
    assert np.array_equal(actual_audio, sdk_cpp_audio)
    cli_audio_wav = tmp_path / "native-audio.wav"
    _write_wav_f32(cli_audio_wav, actual_audio, ref_sr)

    with evidence_stage("comparison"):
        v_psnr, v_rmse, v_max_abs, v_cos = _video_metrics(actual_video, expected_video)
        a_snr, a_cos, a_spec_cos, a_max_abs = _audio_metrics(actual_audio, expected_audio)

        # Negative control: reversed-frame video & reversed audio must fail enforced thresholds
        wrong_v_psnr, wrong_v_rmse, _, wrong_v_cos = _video_metrics(
            actual_video[::-1], expected_video
        )
        wrong_a_snr, wrong_a_cos, _, _ = _audio_metrics(actual_audio[::-1], expected_audio)
        assert not (
            wrong_v_psnr >= float(case["video_psnr_min_db"])
            and wrong_v_rmse <= float(case["video_rmse_max"])
            and wrong_v_cos >= float(case["video_cosine_min"])
        ), "Reversed-video negative control unexpectedly passed all video thresholds"
        assert not (
            wrong_a_snr >= float(case["audio_snr_min_db"])
            and wrong_a_cos >= float(case["audio_cosine_min"])
        ), "Reversed-audio negative control unexpectedly passed audio thresholds"

        # For I2AV, also verify that frame 0 visually matches the center-cropped input image!
        first_frame_psnr = None
        f0_native_npz = tmp_path / "native-frame0.npz"
        f0_cropped_npz = tmp_path / "cropped-input.npz"
        if input_image_path is not None:
            from diffusers.video_processor import VideoProcessor

            pil_ref = Image.open(input_image_path).convert("RGB")
            cropped_in = (
                VideoProcessor(vae_scale_factor=8)
                .preprocess(pil_ref, height=h_px, width=w_px, resize_mode="crop")[0]
                .permute(1, 2, 0)
                .numpy()
                * 0.5
                + 0.5
            ).astype(np.float32)
            np.savez_compressed(f0_native_npz, frame=np.asarray(actual_video[0], dtype=np.float32))
            np.savez_compressed(f0_cropped_npz, frame=cropped_in)
            f0_mse = float(
                np.mean((actual_video[0].astype(np.float64) - cropped_in.astype(np.float64)) ** 2)
            )
            first_frame_psnr = 99.0 if f0_mse == 0.0 else float(-10.0 * math.log10(f0_mse))

        native_gif = tmp_path / "native-preview.gif"
        ref_gif = tmp_path / "reference-preview.gif"
        ref_wav = tmp_path / "reference-audio.wav"
        mid_f = (num_f + 1) // 2
        native_npz_0 = tmp_path / "native-frames-part0.npz"
        native_npz_1 = tmp_path / "native-frames-part1.npz"
        native_npz_full = tmp_path / "native-frames-full.npz"
        ref_npz_0 = tmp_path / "reference-frames-part0.npz"
        ref_npz_1 = tmp_path / "reference-frames-part1.npz"
        ref_npz_full = tmp_path / "reference-frames-full.npz"
        _write_wav_f32(ref_wav, expected_audio, ref_sr)

        sample_idx = sorted({0, num_f // 4, num_f // 2, (3 * num_f) // 4, num_f - 1})
        np.savez_compressed(native_npz_0, frames=np.asarray(actual_video[:mid_f], dtype=np.float32))
        np.savez_compressed(native_npz_1, frames=np.asarray(actual_video[mid_f:], dtype=np.float32))
        np.savez_compressed(native_npz_full, frames=np.asarray(actual_video, dtype=np.float32))
        np.savez_compressed(ref_npz_0, frames=np.asarray(expected_video[:mid_f], dtype=np.float32))
        np.savez_compressed(ref_npz_1, frames=np.asarray(expected_video[mid_f:], dtype=np.float32))
        np.savez_compressed(ref_npz_full, frames=np.asarray(expected_video, dtype=np.float32))

        if evidence_enabled():
            for out_gif, vid in ((native_gif, actual_video), (ref_gif, expected_video)):
                pil_frames = [
                    Image.fromarray(
                        np.rint(np.clip(vid[i], 0.0, 1.0) * 255.0).astype(np.uint8)
                    ).resize((w_px // 2, h_px // 2))
                    for i in sample_idx
                ]
                pil_frames[0].save(
                    out_gif, save_all=True, append_images=pil_frames[1:], duration=400, loop=0
                )

        record_evidence(
            "native",
            {
                "task": case["task_mode"],
                "video_preview": native_gif if native_gif.is_file() else native_npz_0,
                "audio": cli_audio_wav,
                "video_shape": list(vid_shape),
                "audio_samples": int(actual_audio.shape[0]),
                "sample_rate": 44100,
            },
        )
        record_evidence(
            "reference",
            {
                "mode": "official_diffusers",
                "video_preview": ref_gif if ref_gif.is_file() else ref_npz_0,
                "audio": ref_wav,
                "video_shape": list(vid_shape),
                "audio_samples": int(expected_audio.shape[0]),
                "sample_rate": 44100,
            },
        )
        if evidence_enabled():
            views = []
            if input_image_path is not None:
                views.append(
                    {
                        "title": "Conditioning input image",
                        "image": input_image_path,
                        "caption": f"Input image fed to {case['task_mode']}",
                    }
                )
            views.extend(
                [
                    {
                        "title": "Native generated video preview",
                        "image": native_gif,
                        "caption": f"Frames {sample_idx} (PSNR={v_psnr:.2f} dB, cosine={v_cos:.6f})",
                    },
                    {
                        "title": "Reference Diffusers video preview",
                        "image": ref_gif,
                        "caption": f"Frames {sample_idx} from Kandinsky6TI2VAPipeline",
                    },
                    {
                        "title": "Native 44.1 kHz audio",
                        "audio": cli_audio_wav,
                        "caption": f"Complete 44.1 kHz mono waveform (SNR={a_snr:.2f} dB, cosine={a_cos:.6f})",
                    },
                    {
                        "title": "Reference 44.1 kHz audio",
                        "audio": ref_wav,
                        "caption": "Reference 44.1 kHz mono waveform",
                    },
                ]
            )
            record_evidence("views", views)

        min_frame_psnr_bound = float(case["video_psnr_min_db"]) - 6.0
        min_frame_cos_bound = float(case["video_cosine_min"]) - 0.015

        # Negative control 1: single-frame corruption must fail per-frame parity bounds even when
        # whole-clip PSNR stays higher!
        corrupt_single = np.array(actual_video[:mid_f], copy=True)
        corrupt_single[-1] = 1.0 - corrupt_single[-1]
        bad_f_psnr, _, _, bad_f_cos = _video_metrics(
            corrupt_single[-1:], expected_video[mid_f - 1 : mid_f]
        )
        assert not (bad_f_psnr >= min_frame_psnr_bound and bad_f_cos >= min_frame_cos_bound), (
            "Single-frame corruption negative control unexpectedly passed per-frame bounds"
        )

        record_evidence(
            "reference_comparison",
            {
                "label": f"{case['name']} full_video",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_npz_full,
                "reference": ref_npz_full,
                "checks": [
                    {
                        "name": "full_video_psnr",
                        "label": "Full-clip video PSNR (dB)",
                        "scope": "independent_reference",
                        "actual": v_psnr,
                        "operator": ">=",
                        "expected": float(case["video_psnr_min_db"]),
                        "passed": v_psnr >= float(case["video_psnr_min_db"]),
                    },
                    {
                        "name": "full_video_rmse",
                        "label": "Full-clip video RMSE",
                        "scope": "independent_reference",
                        "actual": v_rmse,
                        "operator": "<=",
                        "expected": float(case["video_rmse_max"]),
                        "passed": v_rmse <= float(case["video_rmse_max"]),
                    },
                    {
                        "name": "full_video_cosine",
                        "label": "Full-clip video cosine similarity",
                        "scope": "independent_reference",
                        "actual": v_cos,
                        "operator": ">=",
                        "expected": float(case["video_cosine_min"]),
                        "passed": v_cos >= float(case["video_cosine_min"]),
                    },
                ],
            },
        )

        part_metrics: list[tuple[float, float, float, float, float]] = []
        for part_idx, n_part, r_part, a_slice, e_slice in (
            (0, native_npz_0, ref_npz_0, actual_video[:mid_f], expected_video[:mid_f]),
            (1, native_npz_1, ref_npz_1, actual_video[mid_f:], expected_video[mid_f:]),
        ):
            p_psnr, p_rmse, _, p_cos = _video_metrics(a_slice, e_slice)
            per_f = [
                _video_metrics(a_slice[f : f + 1], e_slice[f : f + 1])
                for f in range(a_slice.shape[0])
            ]
            p_min_f_psnr = min(m[0] for m in per_f)
            p_min_f_cos = min(m[3] for m in per_f)
            part_metrics.append((p_psnr, p_rmse, p_cos, p_min_f_psnr, p_min_f_cos))
            record_evidence(
                "reference_comparison",
                {
                    "label": f"{case['name']} video part {part_idx}",
                    "scope": "independent_reference",
                    "enforced": True,
                    "native": n_part,
                    "reference": r_part,
                    "checks": [
                        {
                            "name": "video_psnr",
                            "label": "Video PSNR (dB)",
                            "scope": "independent_reference",
                            "actual": p_psnr,
                            "operator": ">=",
                            "expected": float(case["video_psnr_min_db"]),
                            "passed": p_psnr >= float(case["video_psnr_min_db"]),
                        },
                        {
                            "name": "video_rmse",
                            "label": "Video RMSE",
                            "scope": "independent_reference",
                            "actual": p_rmse,
                            "operator": "<=",
                            "expected": float(case["video_rmse_max"]),
                            "passed": p_rmse <= float(case["video_rmse_max"]),
                        },
                        {
                            "name": "video_cosine",
                            "label": "Video cosine similarity",
                            "scope": "independent_reference",
                            "actual": p_cos,
                            "operator": ">=",
                            "expected": float(case["video_cosine_min"]),
                            "passed": p_cos >= float(case["video_cosine_min"]),
                        },
                        {
                            "name": "min_frame_psnr",
                            "label": "Min single-frame PSNR (dB)",
                            "scope": "independent_reference",
                            "actual": p_min_f_psnr,
                            "operator": ">=",
                            "expected": min_frame_psnr_bound,
                            "passed": p_min_f_psnr >= min_frame_psnr_bound,
                        },
                        {
                            "name": "min_frame_cosine",
                            "label": "Min single-frame cosine similarity",
                            "scope": "independent_reference",
                            "actual": p_min_f_cos,
                            "operator": ">=",
                            "expected": min_frame_cos_bound,
                            "passed": p_min_f_cos >= min_frame_cos_bound,
                        },
                    ],
                },
            )
        audio_checks = [
            {
                "name": "audio_snr",
                "label": "Audio SNR (dB)",
                "scope": "independent_reference",
                "actual": a_snr,
                "operator": ">=",
                "expected": float(case["audio_snr_min_db"]),
                "passed": a_snr >= float(case["audio_snr_min_db"]),
            },
            {
                "name": "audio_cosine",
                "label": "Audio cosine similarity",
                "scope": "independent_reference",
                "actual": a_cos,
                "operator": ">=",
                "expected": float(case["audio_cosine_min"]),
                "passed": a_cos >= float(case["audio_cosine_min"]),
            },
            {
                "name": "audio_spec_cosine",
                "label": "Audio STFT log-magnitude cosine",
                "scope": "independent_reference",
                "actual": a_spec_cos,
                "operator": ">=",
                "expected": float(case["audio_spec_cosine_min"]),
                "passed": a_spec_cos >= float(case["audio_spec_cosine_min"]),
            },
            {
                "name": "audio_max_abs",
                "label": "Audio max abs error",
                "scope": "independent_reference",
                "actual": a_max_abs,
                "operator": "<=",
                "expected": float(case["audio_max_abs"]),
                "passed": a_max_abs <= float(case["audio_max_abs"]),
            },
        ]
        record_evidence(
            "reference_comparison",
            {
                "label": f"{case['name']} audio",
                "scope": "independent_reference",
                "enforced": True,
                "native": cli_audio_wav,
                "reference": ref_wav,
                "checks": audio_checks,
            },
        )
        if input_image_path is not None and first_frame_psnr is not None:
            record_evidence(
                "reference_comparison",
                {
                    "label": f"{case['name']} initial_image_conditioning",
                    "scope": "independent_reference",
                    "enforced": True,
                    "native": f0_native_npz,
                    "reference": f0_cropped_npz,
                    "checks": [
                        {
                            "name": "first_frame_vs_input_psnr",
                            "label": "Frame 0 vs center-cropped input PSNR (dB)",
                            "scope": "independent_reference",
                            "actual": first_frame_psnr,
                            "operator": ">=",
                            "expected": 18.0,
                            "passed": first_frame_psnr >= 18.0,
                        }
                    ],
                },
            )
        record_evidence(
            "metrics",
            {
                "video": {
                    "psnr_db": v_psnr,
                    "rmse": v_rmse,
                    "max_abs_error": v_max_abs,
                    "cosine": v_cos,
                    "reversed_control_psnr_db": wrong_v_psnr,
                    "first_frame_vs_input_psnr_db": first_frame_psnr,
                },
                "audio": {
                    "snr_db": a_snr,
                    "cosine": a_cos,
                    "spec_cosine": a_spec_cos,
                    "max_abs_error": a_max_abs,
                    "reversed_control_snr_db": wrong_a_snr,
                },
            },
        )

        print(
            f"[{case_name}] Video PSNR={v_psnr:.2f} dB (control {wrong_v_psnr:.2f} dB), RMSE={v_rmse:.5f}, cos={v_cos:.6f}; "
            f"Audio SNR={a_snr:.2f} dB (control {wrong_a_snr:.2f} dB), cos={a_cos:.6f}, spec_cos={a_spec_cos:.6f}, max_abs={a_max_abs:.5f}",
            flush=True,
        )
        assert v_psnr >= float(case["video_psnr_min_db"])
        assert v_rmse <= float(case["video_rmse_max"])
        assert v_cos >= float(case["video_cosine_min"])
        for p_psnr, p_rmse, p_cos, p_min_f_psnr, p_min_f_cos in part_metrics:
            assert p_psnr >= float(case["video_psnr_min_db"])
            assert p_rmse <= float(case["video_rmse_max"])
            assert p_cos >= float(case["video_cosine_min"])
            assert p_min_f_psnr >= min_frame_psnr_bound
            assert p_min_f_cos >= min_frame_cos_bound
        assert a_snr >= float(case["audio_snr_min_db"])
        assert a_cos >= float(case["audio_cosine_min"])
        assert a_spec_cos >= float(case["audio_spec_cosine_min"])
        assert a_max_abs <= float(case["audio_max_abs"])
        if first_frame_psnr is not None:
            assert first_frame_psnr >= 18.0, (
                f"I2AV first frame drifted from input image (PSNR={first_frame_psnr:.2f} dB)"
            )
