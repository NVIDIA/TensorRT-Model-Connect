# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned checkpoint-to-native-runtime proof."""

from __future__ import annotations

from tools.e2e_evidence import evidence_stage, record_evidence

import gc
from importlib.metadata import version
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import numpy as np

from tensorrt_model_connect import BuildRequest, build


_TEST_DIR = Path(__file__).resolve().parent
_FAMILY = _TEST_DIR.parent.name
_MPI_RANK_ZERO = re.compile(r"^\[[^,]+,0\]<stdout>:(.*)$")


def _load_cases() -> dict[str, tuple[dict, dict]]:
    cases: dict[str, tuple[dict, dict]] = {}
    for path in sorted((_TEST_DIR / "manifests").glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == _FAMILY, path
        assert manifest["task"] == "text_continuation", path
        assert isinstance(manifest["precision"], str), path
        assert isinstance(manifest["max_sequence_length"], int), path
        assert isinstance(manifest["tensor_parallel_size"], int), path
        for case in manifest["testcases"]:
            name = case["name"]
            assert name not in cases, name
            cases[name] = (manifest, case)
    assert cases, f"{_FAMILY} has no E2E cases"
    return cases


_CASES = _load_cases()


def _csv_values(values: list[str]) -> set[str]:
    return {item.strip() for value in values for item in str(value).split(",") if item.strip()}


def _selection(config) -> set[str]:
    selected = _csv_values(config.getoption("--e2e-model", default=[]) or [])
    selected |= _csv_values(config.getoption("--e2e-testcase", default=[]) or [])
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        path = Path(models_file)
        assert path.is_file(), f"E2E models file does not exist: {path}"
        selected |= {
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    return selected


def _require_selected(case_name: str, manifest: dict, config) -> None:
    selected = _selection(config)
    enabled = os.environ.get("TRTMC_E2E") == "1"
    if not enabled and not selected:
        pytest.skip("real family E2E requires TRTMC_E2E=1 or an explicit E2E selection")
    if selected and not ({_FAMILY, manifest["name"], case_name} & selected):
        pytest.skip(f"{case_name} was not selected")


def _required_environment(tp_size: int):
    runtime_value = os.environ.get("TRTMC_RUNTIME_ROOT")
    assert runtime_value, "selected E2E requires TRTMC_RUNTIME_ROOT"
    runtime_root = Path(runtime_value).resolve()
    build_dir = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime_root).resolve()
    sdk = build_dir / "k2_horizon_sdk"
    targets = [sdk.name]
    if override := os.environ.get("TRTMC_BINARY"):
        binary = Path(override).resolve()
        assert binary.is_file() and os.access(binary, os.X_OK), binary
    elif build_dir != runtime_root and os.access(runtime_root / "trtmc", os.X_OK):
        binary = runtime_root / "trtmc"
    else:
        binary = build_dir / "trtmc"
        targets.append("trtmc")
    if (build_dir / "CMakeCache.txt").is_file() and os.access(build_dir, os.W_OK):
        subprocess.run(["cmake", "--build", str(build_dir), "--target", *targets], check=True, timeout=1800)
    for exe in (sdk, binary):
        assert exe.is_file() and os.access(exe, os.X_OK), exe
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file(), runtime_root
    assert (runtime_root / f"libtrtmc_model_{_FAMILY}.so").is_file(), runtime_root

    import torch

    assert torch.cuda.is_available(), "selected E2E requires CUDA"
    assert torch.cuda.device_count() >= tp_size, (
        f"{_FAMILY} TP{tp_size} requires {tp_size} visible GPUs; found {torch.cuda.device_count()}"
    )
    if tp_size > 1:
        assert shutil.which("mpirun"), "selected TP E2E requires mpirun"
    return binary, runtime_root, torch, sdk


def _checkpoint(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest.get("hf_revision"),
        )
    )
    assert (path / "config.json").is_file(), path
    return path


def _prompt(case: dict) -> str:
    if "prompt" in case:
        prompt = case["prompt"]
        assert isinstance(prompt, str) and prompt, case["name"]
        return prompt
    repeated = case["prompt_repeat"]
    count = int(repeated["count"])
    assert count > 0
    return str(repeated["separator"]).join([str(repeated["text"])] * count) + str(
        repeated.get("suffix", "")
    )


def _thresholds(case_name: str) -> dict[str, float]:
    path = _TEST_DIR / "thresholds" / f"{case_name}.json"
    assert path.is_file(), f"missing threshold file: {path}"
    payload = json.loads(path.read_text(encoding="utf-8"))
    thresholds = payload["threshold_overrides"]
    assert isinstance(thresholds, dict) and thresholds, path
    return thresholds


def _build_bundle(manifest: dict, model_dir: Path, bundle: Path) -> None:
    quantization = manifest.get("quantization")
    assert quantization is None or isinstance(quantization, str)
    fp32_layers = tuple(manifest.get("fp32_layers", ()))
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=_FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            max_sequence_length=manifest["max_sequence_length"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            quantization=quantization,
            fp32_layers=fp32_layers,
        )
    )
    assert bundle.is_file() and bundle.stat().st_size > 0, bundle


def _assert_rank_sections(binary: Path, bundle: Path, tp_size: int) -> None:
    inspected = subprocess.run(
        [str(binary), "inspect", str(bundle)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    record_evidence("commands", {"argv": getattr(inspected, "args", None)})
    record_evidence("native", {"stdout": getattr(inspected, "stdout", None), "stderr": getattr(inspected, "stderr", None)})
    payload = json.loads(inspected.stdout)
    assert payload["family"] == _FAMILY
    assert payload["task"] == "text_continuation"
    if tp_size > 1:
        rank_sections = {
            name
            for name in payload["sections"]
            if name.startswith("engine.rank") and name.endswith(".plan")
        }
        assert rank_sections == {f"engine.rank{rank}.plan" for rank in range(tp_size)}


def _native_arguments(bundle: Path, runtime_root: Path, prompt: str, case: dict) -> list[str]:
    arguments = [
        "run",
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        "--prompt",
        prompt,
        "--max-new-tokens",
        str(case["max_new_tokens"]),
    ]
    options = {
        "temperature": "--temperature",
        "top_k": "--top-k",
        "top_p": "--top-p",
        "min_p": "--min-p",
        "seed": "--seed",
        "repetition_penalty": "--repetition-penalty",
        "use_chat_template": "--use-chat-template",
        "enable_thinking": "--enable-thinking",
    }
    for field, option in options.items():
        if field not in case:
            continue
        value = case[field]
        if isinstance(value, bool):
            value = "true" if value else "false"
        arguments.extend([option, str(value)])
    return arguments


def _run_native(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    prompt: str,
    case: dict,
    tp_size: int,
    tmp_path: Path,
) -> dict:
    command = [str(binary), *_native_arguments(bundle, runtime_root, prompt, case)]
    environment = dict(os.environ)
    if tp_size > 1:
        environment["TRTMC_NCCL_RENDEZVOUS"] = str(tmp_path / "nccl.rendezvous")
        prefix = ["mpirun", "--tag-output", "-np", str(tp_size)]
        for name in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "TRTMC_NCCL_RENDEZVOUS"):
            if name in environment:
                prefix.extend(["-x", name])
        command = [*prefix, *command]

    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=600,
            env=environment,
        )
        record_evidence("commands", {"argv": getattr(completed, "args", None)})
        record_evidence("native", {"stdout": getattr(completed, "stdout", None), "stderr": getattr(completed, "stderr", None)})
    except subprocess.TimeoutExpired as error:
        stderr = error.stderr or ""
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        log = tmp_path / "native-timeout.stderr.log"
        log.write_text(str(stderr), encoding="utf-8")
        raise RuntimeError(f"K2-Horizon native generation timed out; full stderr: {log}") from error
    if tp_size == 1:
        return json.loads(completed.stdout)

    rank_zero_payloads = []
    for line in completed.stdout.splitlines():
        match = _MPI_RANK_ZERO.fullmatch(line)
        if match and match.group(1).lstrip().startswith("{"):
            rank_zero_payloads.append(match.group(1))
    assert len(rank_zero_payloads) == 1, completed.stdout
    return json.loads(rank_zero_payloads[0])


def _render_prompt(tokenizer, prompt: str, case: dict):
    if not case.get("use_chat_template", False):
        return tokenizer(prompt, return_tensors="pt")
    options = {"tokenize": False, "add_generation_prompt": True}
    if "enable_thinking" in case:
        options["enable_thinking"] = case["enable_thinking"]
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        **options,
    )
    return tokenizer(rendered, return_tensors="pt", add_special_tokens=False)


def _is_sampling(case: dict) -> bool:
    return bool(
        case.get("do_sample", False)
        or float(case.get("temperature", 1.0)) not in {0.0, 1.0}
        or int(case.get("top_k", 1)) > 1
        or float(case.get("top_p", 1.0)) < 1.0
        or float(case.get("min_p", 0.0)) > 0.0
    )


def _apply_repetition_penalty(logits, token_ids: list[int], penalty: float):
    if penalty == 1.0:
        return logits
    logits = logits.clone()
    for token_id in set(token_ids):
        logits[token_id] = (
            logits[token_id] * penalty if logits[token_id] < 0 else logits[token_id] / penalty
        )
    return logits


def _allowed_tokens(torch, logits, case: dict, history: list[int]):
    penalty = float(case.get("repetition_penalty", 1.0))
    logits = _apply_repetition_penalty(logits.float(), history, penalty)
    temperature = float(case.get("temperature", 1.0))
    if temperature > 0.0:
        logits = logits / temperature
    probabilities = torch.softmax(logits, dim=-1)
    allowed = torch.ones_like(probabilities, dtype=torch.bool)

    top_k = int(case.get("top_k", 0))
    if top_k > 0 and top_k < probabilities.numel():
        top_indices = torch.topk(probabilities, top_k).indices
        top_mask = torch.zeros_like(allowed)
        top_mask[top_indices] = True
        allowed &= top_mask

    top_p = float(case.get("top_p", 1.0))
    if top_p < 1.0:
        sorted_probabilities, sorted_indices = torch.sort(probabilities, descending=True)
        keep = torch.cumsum(sorted_probabilities, dim=-1) - sorted_probabilities < top_p
        top_p_mask = torch.zeros_like(allowed)
        top_p_mask[sorted_indices[keep]] = True
        allowed &= top_p_mask

    min_p = float(case.get("min_p", 0.0))
    if min_p > 0.0:
        allowed &= probabilities >= probabilities.max() * min_p
    return allowed


def _record_text_diagnostics(native_ids: list[int], reference_ids: list[int]) -> None:
    common = min(len(native_ids), len(reference_ids))
    prefix = next((index for index in range(common) if native_ids[index] != reference_ids[index]), common)
    identical = prefix == len(native_ids) == len(reference_ids)
    record_evidence("diagnostics", {
        "matching_prefix_tokens": prefix,
        "native_token_count": len(native_ids),
        "reference_token_count": len(reference_ids),
        "first_difference": None if identical else {
            "index": prefix,
            "native_token_id": native_ids[prefix] if prefix < len(native_ids) else None,
            "reference_token_id": reference_ids[prefix] if prefix < len(reference_ids) else None,
        },
    })


def _hf_reference(
    model_dir: Path,
    manifest: dict,
    case: dict,
    prompt: str,
    actual_ids: list[int],
    torch,
) -> tuple[list[int], str, float | None, str, np.ndarray]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    trust_remote_code = bool(manifest.get("trust_remote_code", False))
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    reference_precision = case.get(
        "reference_precision",
        manifest.get("reference_precision", manifest["precision"]),
    )
    dtypes = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    assert reference_precision in dtypes, reference_precision
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            trust_remote_code=trust_remote_code,
            dtype=dtypes[reference_precision],
        )
        .eval()
        .to("cuda")
    )
    inputs = _render_prompt(tokenizer, prompt, case).to(model.device)
    prompt_ids = inputs["input_ids"][0].tolist()
    if "expected_prompt_token_ids" in case:
        assert prompt_ids == case["expected_prompt_token_ids"]

    sampling_support = None
    reference_ids: list[int] = []
    reference_text = ""
    with torch.inference_mode():
        if _is_sampling(case):
            output = model(**inputs, use_cache=True)
            past = output.past_key_values
            history = list(prompt_ids)
            attention_mask = inputs.get("attention_mask")
            accepted = 0
            for token_id in actual_ids:
                allowed = _allowed_tokens(torch, output.logits[0, -1], case, history)
                accepted += int(0 <= token_id < allowed.numel() and allowed[token_id].item())
                history.append(token_id)
                next_id = torch.tensor([[token_id]], dtype=torch.long, device=model.device)
                next_inputs = {
                    "input_ids": next_id,
                    "past_key_values": past,
                    "use_cache": True,
                }
                if attention_mask is not None:
                    attention_mask = torch.cat(
                        [
                            attention_mask,
                            torch.ones(
                                (1, 1),
                                dtype=attention_mask.dtype,
                                device=model.device,
                            ),
                        ],
                        dim=1,
                    )
                    next_inputs["attention_mask"] = attention_mask
                output = model(**next_inputs)
                past = output.past_key_values
            sampling_support = accepted / len(actual_ids)
        else:
            generate_options = {
                "max_new_tokens": int(case["max_new_tokens"]),
                "do_sample": False,
            }
            if "repetition_penalty" in case:
                generate_options["repetition_penalty"] = float(case["repetition_penalty"])
            generated = model.generate(
                **inputs,
                **generate_options,
                return_dict_in_generate=True,
                output_scores=True,
            )
            reference_ids = generated.sequences[0, inputs["input_ids"].shape[1] :].tolist()
            reference_text = tokenizer.decode(reference_ids, skip_special_tokens=True).strip()
            reference_logits = np.stack(
                [score[0].detach().float().cpu().numpy() for score in generated.scores],
                axis=0,
            )

    actual_decoded = tokenizer.decode(actual_ids, skip_special_tokens=True).strip()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return reference_ids, reference_text, sampling_support, actual_decoded, reference_logits


def _native_logits(
    bundle: Path,
    model_dir: Path,
    manifest: dict,
    case: dict,
    prompt: str,
) -> np.ndarray:
    from transformers import AutoTokenizer

    from .debug_runner import load_config_from_bundle, load_engine_from_bundle
    from .debug_runner import runner_from_bundle

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=bool(manifest.get("trust_remote_code", False)),
    )
    encoded = _render_prompt(tokenizer, prompt, case)
    input_ids = [int(token) for token in encoded["input_ids"][0].tolist()]
    config = load_config_from_bundle(str(bundle))
    engine_plan, _header = load_engine_from_bundle(str(bundle))
    runner = runner_from_bundle(
        config=config,
        engine_plan=engine_plan,
        bundle_path=str(bundle),
    )
    try:
        outputs = runner.generate(input_ids, int(case["max_new_tokens"]))
    finally:
        runner.close()
    start = max(len(input_ids) - 1, 0)
    selected = outputs[start : start + int(case["max_new_tokens"])]
    return np.stack(
        [np.asarray(output["logits"], dtype=np.float32).reshape(-1) for output in selected],
        axis=0,
    )


def _normalized_edit_distance(left: str, right: str) -> float:
    left = " ".join(left.casefold().split())
    right = " ".join(right.casefold().split())
    if not left and not right:
        return 0.0
    previous = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_character in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_character != right_character),
                )
            )
        previous = current
    return previous[-1] / max(len(left), len(right))


def _text_threshold(thresholds: dict[str, float]) -> float:
    if "contract_ned_threshold" in thresholds:
        _evidence_threshold = thresholds["contract_ned_threshold"]
        record_evidence("thresholds", {**thresholds, "contract_ned_threshold": _evidence_threshold})
        return _evidence_threshold
    _evidence_threshold = thresholds["normalized_text_edit_distance"]
    record_evidence("thresholds", {**thresholds, "contract_ned_threshold": _evidence_threshold})
    return _evidence_threshold


def _assert_numeric_logits(
    native_logits: np.ndarray, reference_logits: np.ndarray, thresholds: dict[str, float]
) -> np.ndarray:
    native_logits = np.asarray(native_logits)
    reference_logits = np.asarray(reference_logits)
    assert native_logits.ndim == reference_logits.ndim == 2
    rows = min(native_logits.shape[0], reference_logits.shape[0])
    columns = min(native_logits.shape[1], reference_logits.shape[1])
    assert rows > 0 and columns > 0
    actual = np.nan_to_num(
        native_logits[:rows, :columns].astype(np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    reference = np.nan_to_num(
        reference_logits[:rows, :columns].astype(np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    actual_norm = np.linalg.norm(actual, axis=1)
    reference_norm = np.linalg.norm(reference, axis=1)
    denominator = actual_norm * reference_norm
    cosines = np.divide(
        np.sum(actual * reference, axis=1),
        denominator,
        out=np.zeros(rows, dtype=np.float64),
        where=(actual_norm >= 1e-12) & (reference_norm >= 1e-12),
    )
    relative_l2 = np.linalg.norm(actual - reference, axis=1) / np.maximum(
        reference_norm, 1e-12
    )
    cosine_ok = float(np.percentile(cosines, 5)) >= thresholds["logit_cosine_p5"]
    relative_l2_ok = float(np.percentile(relative_l2, 95)) <= thresholds["logit_rel_l2_p95"]

    actual_top1 = actual.argmax(axis=1)
    expected_top1 = reference.argmax(axis=1)
    agreement = float((actual_top1 == expected_top1).mean())
    sorted_reference = np.sort(reference, axis=1)
    stable = sorted_reference[:, -1] - sorted_reference[:, -2] >= thresholds["stable_margin"]
    stable_rate = (
        float((actual_top1[stable] == expected_top1[stable]).mean()) if stable.any() else 1.0
    )
    unstable = ~stable
    if unstable.any():
        reference_top5 = np.argsort(reference, axis=1)[:, -5:]
        unstable_rate = float(
            np.mean(
                [actual_top1[index] in reference_top5[index] for index in np.where(unstable)[0]]
            )
        )
    else:
        unstable_rate = 1.0
    token_quality = agreement >= thresholds["token_agreement_rate"] or (
        stable_rate >= thresholds["stable_top1_match_rate"]
        and unstable_rate >= thresholds["unstable_topk_hit_rate"]
    )
    assert cosine_ok or relative_l2_ok
    assert token_quality
    return actual_top1


def test_numeric_logits_match_main_nonfinite_and_vocab_truncation() -> None:
    thresholds = {
        "logit_cosine_p5": 0.99,
        "logit_rel_l2_p95": 0.05,
        "stable_margin": 0.1,
        "stable_top1_match_rate": 0.9,
        "token_agreement_rate": 0.8,
        "unstable_topk_hit_rate": 0.8,
    }
    reference = np.asarray([[np.nan, np.inf, -np.inf]], dtype=np.float32)
    actual = np.pad(reference, ((0, 0), (0, 1)), constant_values=123.0)
    assert _assert_numeric_logits(actual, reference, thresholds).tolist() == [0]


def _assert_correctness(
    payload: dict,
    case: dict,
    thresholds: dict[str, float],
    reference_ids: list[int],
    reference_text: str,
    sampling_support: float | None,
    actual_decoded: str,
    reference_logits: np.ndarray,
    native_logits: np.ndarray,
) -> None:
    actual_ids = payload["token_ids"]
    assert isinstance(actual_ids, list) and actual_ids
    assert all(isinstance(token_id, int) for token_id in actual_ids)
    assert len(actual_ids) <= int(case["max_new_tokens"]), (
        "Task API token_ids must contain generated tokens only"
    )
    actual_text = str(payload["text"]).strip()
    assert _normalized_edit_distance(actual_text, actual_decoded) <= _text_threshold(thresholds)

    if "expected_continuation_token_ids" in case:
        assert actual_ids == case["expected_continuation_token_ids"]
    if "expected_continuation_text" in case:
        assert case["expected_continuation_text"].casefold() in actual_decoded.casefold()
    expected_answers = case.get("expected_answers", ())
    if expected_answers:
        assert any(answer.casefold() in actual_decoded.casefold() for answer in expected_answers)

    if sampling_support is not None:
        threshold = thresholds["unstable_topk_hit_rate"]
        assert sampling_support >= threshold
        return

    assert reference_ids
    common = min(len(actual_ids), len(reference_ids))
    assert common > 0
    agreement = sum(actual_ids[index] == reference_ids[index] for index in range(common)) / common
    if "token_agreement_rate" in thresholds:
        assert agreement >= thresholds["token_agreement_rate"]
        if float(thresholds["token_agreement_rate"]) == 1.0:
            assert actual_ids == reference_ids
    assert _normalized_edit_distance(actual_decoded, reference_text) <= _text_threshold(thresholds)

    _assert_numeric_logits(native_logits, reference_logits, thresholds)
    assert actual_ids == reference_ids == case["expected_continuation_token_ids"]


@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_e2e(case_name: str, request, tmp_path: Path) -> None:
    manifest, case = _CASES[case_name]
    _require_selected(case_name, manifest, request.config)
    record_evidence("inputs", {"manifest": manifest, "case": _CASES[case_name][-1]})
    tp_size = manifest["tensor_parallel_size"]
    binary, runtime_root, torch, sdk = _required_environment(tp_size)
    with evidence_stage("compare"):
        assert version("transformers") == "5.15.0"
    with evidence_stage("compare"):
        assert version("safetensors") == "0.8.0"
    model_dir = _checkpoint(manifest)
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": manifest.get("hf_id"), "hf_revision": manifest.get("hf_revision")})
    prompt = _prompt(case)
    record_evidence("inputs", {"prompt": prompt})
    bundle = tmp_path / manifest["bundle"]

    with evidence_stage("build"):
        _build_bundle(manifest, model_dir, bundle)
    with evidence_stage("compare"):
        _assert_rank_sections(binary, bundle, tp_size)
    with evidence_stage("native"):
        payload = _run_native(
            binary,
            runtime_root,
            bundle,
            prompt,
            case,
            tp_size,
            tmp_path,
        )
    record_evidence("native", payload)
    reruns = int(case.get("determinism_reruns", 0))
    for _ in range(reruns):
        with evidence_stage("native"):
            repeated = _run_native(
                binary,
                runtime_root,
                bundle,
                prompt,
                case,
                tp_size,
                tmp_path,
            )
        record_evidence("native", repeated)
        with evidence_stage("compare"):
            assert repeated["token_ids"] == payload["token_ids"]
        with evidence_stage("compare"):
            assert repeated["text"] == payload["text"]

    with evidence_stage("reference"):
        reference = _hf_reference(
            model_dir,
            manifest,
            case,
            prompt,
            payload["token_ids"],
            torch,
        )
    record_evidence("reference", {"reference_ids": reference[0], "reference_text": reference[1], "sampling_support": reference[2], "actual_decoded": reference[3], "reference_logits": reference[4]})
    if not _is_sampling(case):
        _record_text_diagnostics(payload["token_ids"], reference[0])
    with evidence_stage("native"):
        native_logits = _native_logits(bundle, model_dir, manifest, case, prompt)
    record_evidence("native", native_logits)
    with evidence_stage("compare"):
        _assert_correctness(
            payload,
            case,
            record_evidence("thresholds", _thresholds(case_name)),
            *reference,
            native_logits,
        )
    with evidence_stage("sdk"):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                                  trust_remote_code=manifest["trust_remote_code"])
        prefix = _render_prompt(tokenizer, prompt, case)["input_ids"][0].tolist()
        fixture = tmp_path / "sdk-expectations.json"
        fixture.write_text(json.dumps({"prompt": prompt, "prefix_ids": prefix,
                                       "max_new_tokens": case["max_new_tokens"],
                                       "token_ids": reference[0], "text": payload["text"]}))
        command = [str(sdk), str(bundle), str(runtime_root), str(fixture)]
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=300)
