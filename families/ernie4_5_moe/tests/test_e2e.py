# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned ERNIE MoE parity through native incremental text continuation.

An unquantized fp32 case must reproduce the FP32 ``transformers`` greedy tokens exactly. A bf16
or quantized (``quantization`` in the manifest) case is teacher-forced instead: the bundle's
engine is fed the FP32 ``transformers`` greedy tokens one step at a time, like the native
runtime, for ``prompts`` and ``teacher_forced_prompts``. At every step the engine is scored
against the FP32 logits of the same prefix (case fields):

* ``teacher_forced_top1_min``: the share of steps where the engine picks the FP32 token;
* ``teacher_forced_kl_mean``: the mean KL(FP32 || engine).

The native runtime runs ``prompts`` greedily and must pick the engine's token at every step
while its text still follows the FP32 tokens. A free-running bf16 or FP8 continuation may leave
the FP32 text after one near tie, so its later tokens are not compared.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
from functools import cache
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

from ._checkpoint import checkpoint_record

FAMILY = "ernie4_5_moe"
TASKS = frozenset({"text_continuation"})
TEST_ROOT = Path(__file__).resolve().parent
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
                for word in (
                    "error",
                    "cosine",
                    "atol",
                    "rtol",
                    "snr",
                    "rmse",
                    "max_abs",
                    "teacher_forced",
                )
            )
        },
    )
    for asset_key in ("image", "test_image", "audio"):
        if asset_key in case:
            for asset_path in (TEST_ROOT / case[asset_key], TEST_ROOT / "data" / case[asset_key]):
                if asset_path.is_file():
                    record_evidence("inputs", {asset_key: asset_path})
                    break
    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _, manifest, case = CASES[case_name]
    with evidence_stage("checkpoint"):
        directory = _model_dir(manifest)
        record_evidence(
            "checkpoint",
            checkpoint_record(
                directory,
                manifest,
                local_override=bool(os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")),
            ),
        )
    binary, runtime_root = _runtime()
    with evidence_stage("reference"):
        tokenizer = AutoTokenizer.from_pretrained(directory)
    tokenizer_json = tmp_path / "tokenizer.json"
    tokenizer_json.write_text(tokenizer.backend_tokenizer.to_str())
    for prompt in [*case["prompts"], "A small test. 中文 café １２３."]:
        completed = subprocess.run(
            [str(_native_test_binary("test_ernie4_5_moe_tokenizer")), str(tokenizer_json), prompt],
            capture_output=True,
            text=True,
            check=False,
        )
        with evidence_stage("comparison"):
            assert completed.returncode == 0, completed.stderr
        with evidence_stage("comparison"):
            assert json.loads(completed.stdout) == tokenizer.encode(prompt)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(directory, bundle, manifest)
    record_evidence("bundle", {"path": str(bundle), "manifest": manifest})
    if manifest["precision"] != "fp32" or manifest.get("quantization"):
        _check_teacher_forced(directory, tokenizer, binary, runtime_root, bundle, manifest, case)
        return
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    with evidence_stage("reference"):
        reference = (
            AutoModelForCausalLM.from_pretrained(
                directory, dtype=torch.float32, attn_implementation="eager"
            )
            .eval()
            .to("cuda")
        )
    expected = []
    for prompt in case["prompts"]:
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with evidence_stage("reference"), torch.no_grad():
            generated = reference.generate(
                **inputs, do_sample=False, max_new_tokens=case["max_new_tokens"]
            )
        ids = generated[0, inputs["input_ids"].shape[1] :].tolist()
        expected.append((ids, tokenizer.decode(ids, skip_special_tokens=True)))
    # Retain only the oracle outputs before loading the second full FP32 model.
    del reference, inputs, generated
    gc.collect()
    torch.cuda.empty_cache()
    for prompt, (expected_ids, expected_text) in zip(case["prompts"], expected):
        payload = _run_json(
            binary,
            runtime_root,
            bundle,
            case,
            "run",
            "--task",
            manifest["task"],
            "--prompt",
            prompt,
            "--max-new-tokens",
            str(case["max_new_tokens"]),
        )
        record_evidence("inputs", {"prompt": prompt})
        record_evidence("thresholds", {"token_ids": "exact equality", "text": "exact equality"})
        record_evidence("native", payload)
        record_evidence(
            "reference",
            {"mode": "hf_transformers", "token_ids": expected_ids, "text": expected_text},
        )
        with evidence_stage("comparison"):
            assert payload["token_ids"] == expected_ids
        with evidence_stage("comparison"):
            assert payload["text"] == expected_text
        with evidence_stage("comparison"):
            assert expected_text.strip()
        token_mismatch = int(payload["token_ids"] != expected_ids)
        text_mismatch = int(payload["text"] != expected_text)
        _record_comparison(
            tmp_path,
            f"generation-{len(expected_ids)}-{len(expected_text)}",
            payload,
            {"token_ids": expected_ids, "text": expected_text},
            [
                {
                    "name": "token_mismatch",
                    "actual": token_mismatch,
                    "operator": "==",
                    "expected": 0,
                    "passed": token_mismatch == 0,
                },
                {
                    "name": "text_mismatch",
                    "actual": text_mismatch,
                    "operator": "==",
                    "expected": 0,
                    "passed": text_mismatch == 0,
                },
            ],
        )
        print(f"ERNIE generated {len(expected_ids)} exact tokens: {expected_text!r}")

    # Exercise request-local device-cache reset on one loaded model, including
    # a repeated prompt after a different prompt has used the same buffers.
    requests = [
        {"prompt": prompt, "max_new_tokens": case["max_new_tokens"]} for prompt in case["prompts"]
    ]
    requests.append(requests[0])
    expected_repeated = [{"token_ids": ids, "text": text} for ids, text in expected]
    expected_repeated.append(expected_repeated[0])
    with evidence_stage("runtime"):
        repeated = subprocess.run(
            [str(_native_test_binary("test_ernie4_5_moe_runtime")), str(bundle), str(runtime_root)],
            input=json.dumps(requests),
            text=True,
            capture_output=True,
            check=False,
            timeout=int(case.get("runtime_timeout_s", 3600)),
        )
        assert repeated.returncode == 0, repeated.stderr + repeated.stdout
        actual_repeated = json.loads(repeated.stdout.splitlines()[-1])
    with evidence_stage("comparison"):
        assert actual_repeated == expected_repeated
    _record_comparison(
        tmp_path,
        "repeated-generations",
        actual_repeated,
        expected_repeated,
        [
            {
                "name": "generation_mismatch",
                "actual": int(actual_repeated != expected_repeated),
                "operator": "==",
                "expected": 0,
                "passed": actual_repeated == expected_repeated,
            }
        ],
    )


def _read_section(bundle: Path, name: str) -> bytes:
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _reference_continuations(directory, tokenizer, prompts, max_new_tokens):
    """FP32 ``transformers`` greedy tokens per prompt and the FP32 logits that chose them."""
    import gc

    import torch
    from transformers import AutoModelForCausalLM

    matmul_precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        with evidence_stage("reference"):
            reference = (
                AutoModelForCausalLM.from_pretrained(
                    directory, dtype=torch.float32, attn_implementation="eager"
                )
                .eval()
                .to("cuda")
            )
        result = []
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            prompt_ids = inputs["input_ids"][0].tolist()
            with evidence_stage("reference"), torch.no_grad():
                generated = reference.generate(
                    **inputs, do_sample=False, max_new_tokens=max_new_tokens
                )
                tokens = generated[0, len(prompt_ids) :].tolist()
                ids = torch.tensor([prompt_ids + tokens[:-1]], device="cuda")
                logits = reference(input_ids=ids).logits[0, len(prompt_ids) - 1 :].float().cpu()
            result.append((prompt_ids, tokens, logits))
        del reference, inputs, generated, ids
    finally:
        torch.set_float32_matmul_precision(matmul_precision)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _engine_logits(bundle: Path, sequences: list[tuple[list[int], list[int]]]):
    """The bundle's engine fed ``prompt + forced[:-1]`` one token at a time.

    Driven like the native runtime: zeroed KV cache per sequence, ``present`` copied into
    ``cache`` on the device after each step. Returns the logits rows from the last prompt
    token on, one per forced token.
    """
    import gc

    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle, "model.plan")
    )
    context = engine.create_execution_context()
    types = {trt.float32: torch.float32, trt.int32: torch.int32}
    tensors = {}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        shape = tuple(engine.get_tensor_shape(name))
        dtype = types[engine.get_tensor_dtype(name)]
        tensors[name] = torch.zeros(shape, dtype=dtype, device="cuda")
        context.set_tensor_address(name, tensors[name].data_ptr())
    pairs = [
        (tensor, tensors["present_" + name.removeprefix("cache_")])
        for name, tensor in tensors.items()
        if name.startswith("cache_")
    ]
    assert pairs and tensors["logits"].numel() == tensors["logits"].shape[-1]
    stream = torch.cuda.current_stream()
    result = []
    for prompt_ids, forced in sequences:
        for state, _ in pairs:
            state.zero_()
        rows = []
        for position, token in enumerate(prompt_ids + forced[:-1]):
            tensors["input_ids"].fill_(token)
            tensors["position"].fill_(position)
            assert context.execute_async_v3(stream.cuda_stream)
            for state, present in pairs:
                state.copy_(present)
            if position >= len(prompt_ids) - 1:
                rows.append(tensors["logits"].reshape(-1).clone())
        stream.synchronize()
        result.append(torch.stack(rows).cpu())
    del context, engine, tensors, pairs
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _teacher_forced_scores(expected, actual):
    """Per forced step: FP32 gap of the engine's pick, top-1 agreement and KL(FP32 || engine)."""
    import torch

    picks = actual.argmax(-1)
    gaps = (expected.max(-1).values - expected.gather(-1, picks[:, None])[:, 0]).tolist()
    agree = (picks == expected.argmax(-1)).tolist()
    target = torch.log_softmax(expected.double(), -1)
    kl = (target.exp() * (target - torch.log_softmax(actual.double(), -1))).sum(-1)
    return gaps, agree, picks.tolist(), kl.tolist()


def _check_teacher_forced(directory, tokenizer, binary, runtime_root, bundle, manifest, case):
    """Feed the FP32 greedy tokens through the bundle's engine and score every step."""
    import torch

    thresholds = {
        key: float(case[key]) for key in ("teacher_forced_top1_min", "teacher_forced_kl_mean")
    }
    record_evidence("thresholds", thresholds)
    label = manifest.get("quantization") or manifest["precision"]
    prompts = [*case["prompts"], *case.get("teacher_forced_prompts", ())]
    native = []
    for prompt in case["prompts"]:
        payload = _run_json(
            binary,
            runtime_root,
            bundle,
            case,
            "run",
            "--task",
            manifest["task"],
            "--prompt",
            prompt,
            "--max-new-tokens",
            str(case["max_new_tokens"]),
        )
        record_evidence("native", {"prompt": prompt, **payload})
        with evidence_stage("comparison"):
            assert payload["token_ids"] and payload["text"].strip()
            assert payload["text"] == tokenizer.decode(
                payload["token_ids"], skip_special_tokens=True
            )
        native.append(payload["token_ids"])
    references = _reference_continuations(directory, tokenizer, prompts, case["max_new_tokens"])
    with evidence_stage("runtime"):
        engine_rows = _engine_logits(bundle, [(ids, tokens) for ids, tokens, _ in references])
    gaps, agree, kl = [], [], []
    for index, (prompt, (prompt_ids, tokens, expected), actual) in enumerate(
        zip(prompts, references, engine_rows)
    ):
        with evidence_stage("comparison"):
            assert actual.shape == expected.shape and torch.isfinite(actual).all()
        step_gaps, step_agree, picks, step_kl = _teacher_forced_scores(expected, actual)
        record_evidence(
            "reference",
            {
                "mode": "hf_transformers_fp32_teacher_forced",
                "prompt": prompt,
                "token_ids": tokens,
                "text": tokenizer.decode(tokens, skip_special_tokens=True),
                "engine_picks": picks,
                "fp32_gaps": step_gaps,
                "kl": step_kl,
            },
        )
        note = ""
        if index < len(native):
            # While the runtime follows the FP32 prefix it must pick what the forced engine picks.
            native_ids = native[index]
            shared = next(
                (i for i, (a, b) in enumerate(zip(native_ids, tokens)) if a != b),
                min(len(native_ids), len(tokens)),
            )
            compared = min(shared + 1, len(native_ids), len(picks))
            with evidence_stage("comparison"):
                assert native_ids[:compared] == picks[:compared], (prompt, native_ids, picks)
            note = f"; native runtime follows FP32 for {shared} tokens"
        print(
            f"ERNIE {label} {prompt!r}: {len(tokens)} steps, "
            f"top-1 {sum(step_agree)}/{len(step_agree)}, KL mean "
            f"{sum(step_kl) / len(step_kl):.4f} max {max(step_kl):.4f}; FP32 gap of the other "
            f"picks {[(i, round(g, 3)) for i, (g, a) in enumerate(zip(step_gaps, step_agree)) if not a]}"
            f"{note}"
        )
        gaps += step_gaps
        agree += step_agree
        kl += step_kl
    top1, kl_mean = sum(agree) / len(agree), sum(kl) / len(kl)
    print(
        f"ERNIE {label} teacher-forced over {len(kl)} steps: top-1 "
        f"{top1:.4f}, KL mean {kl_mean:.4f}, largest FP32 gap of an engine pick {max(gaps):.3f}"
    )
    record_evidence(
        "metrics", {"top1_agreement": top1, "kl_mean": kl_mean, "max_fp32_gap": max(gaps)}
    )
    with evidence_stage("comparison"):
        assert top1 >= thresholds["teacher_forced_top1_min"], f"top-1 agreement {top1:.4f}"
        assert kl_mean <= thresholds["teacher_forced_kl_mean"], f"KL mean {kl_mean:.4f}"
