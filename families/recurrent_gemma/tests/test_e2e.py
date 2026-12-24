# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the pinned checkpoint through the CLI's public TextContinuation task.

The BF16 bundle must reproduce the Transformers BF16 greedy tokens exactly. A quantized
bundle (``quantization`` in its manifest) must give the expected answer; Transformers BF16,
forced through the native tokens, must rank each of them within
``near_tie_logit_tolerance`` of its top logit; and the bundle's engine, teacher-forced along
a Transformers greedy continuation, must stay within ``teacher_forced_kl_mean``
(``thresholds/<case>.json``).
"""

import json
import os
from pathlib import Path
import re
import struct
import subprocess

import pytest

from tools.e2e_evidence import record_evidence


_FAMILY = "recurrent_gemma"
_DIR = Path(__file__).parent
_MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((_DIR / "manifests").glob("*.json"))
]
_CASES = {
    case["name"]: (manifest, case) for manifest in _MANIFESTS for case in manifest["testcases"]
}


def _selection(config, option):
    return {
        name.strip()
        for value in config.getoption(option, default=[])
        for name in value.split(",")
        if name.strip()
    }


def _require_case(request, case_name):
    model_selection = _selection(request.config, "--e2e-model")
    tests = _selection(request.config, "--e2e-testcase")
    models_file = request.config.getoption("--e2e-models-file", default=None)
    if models_file:
        model_selection.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not model_selection and not tests and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("real RecurrentGemma E2E requires explicit selection")
    names = {manifest["name"] for manifest in _MANIFESTS}
    model_matches = model_selection & ({_FAMILY} | names | _CASES.keys())
    if model_selection and not model_matches:
        pytest.skip("selection belongs to another family")
    candidates = set()
    if not model_selection or _FAMILY in model_matches:
        candidates = set(_CASES)
    else:
        for name, (manifest, _) in _CASES.items():
            if {name, manifest["name"]} & model_matches:
                candidates.add(name)
    if tests and not candidates & tests:
        known = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec")
            and re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
        }
        if model_selection or not tests & known:
            pytest.fail("explicit E2E selection matches no RecurrentGemma case")
    if case_name not in candidates or (tests and case_name not in tests):
        pytest.skip("case was not selected")


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    """Build each manifest's bundle once, on first use."""
    from huggingface_hub import snapshot_download
    from tensorrt_model_connect.build import BuildRequest, build

    built = {}

    def bundle_for(manifest):
        if manifest["name"] not in built:
            checkpoint = Path(
                snapshot_download(
                    manifest["hf_id"],
                    revision=manifest["hf_revision"],
                    local_files_only=True,
                    allow_patterns=["*.json", "tokenizer.model", "*.safetensors"],
                )
            )
            bundle = tmp_path_factory.mktemp(manifest["name"]) / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=checkpoint,
                    output_path=bundle,
                    family=_FAMILY,
                    task=manifest["task"],
                    precision=manifest["precision"],
                    quantization=manifest.get("quantization"),
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                    max_sequence_length=manifest["max_sequence_length"],
                )
            )
            built[manifest["name"]] = checkpoint, bundle
        return built[manifest["name"]]

    return bundle_for


def _restore_reference_rope(model):
    # Transformers 5.2 may leave these non-persistent buffers uninitialized
    # after the meta-device checkpoint load. Use its own RoPE initializer.
    for layer in model.model.layers:
        rope = getattr(layer.temporal_block, "rotary_emb", None)
        if rope is not None:
            frequencies, _ = rope.compute_default_rope_parameters(
                model.config, rope.inv_freq.device
            )
            rope.inv_freq.copy_(frequencies)
            rope.original_inv_freq.copy_(frequencies)


def _reference(checkpoint, prompt, max_new_tokens, chat, forced=None, teacher=None):
    """Greedy BF16 Transformers tokens; with ``forced`` native tokens their top-logit gaps;
    with ``teacher`` (prompt, count) a greedy continuation and its BF16 log-probabilities."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    if chat:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
            return_tensors="pt",
        )
    else:
        ids = tokenizer(prompt, return_tensors="pt").input_ids
    prefix = ids.to("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
    )
    _restore_reference_rope(model)
    model.to("cuda").eval()

    def greedy(history, count, stop):
        # Full-sequence replay keeps the reference independent of our KV and recurrence buffers.
        generated = []
        for _ in range(count):
            logits = model(history, use_cache=False, logits_to_keep=1).logits[:, -1]
            assert torch.isfinite(logits).all()
            token = logits.argmax(-1, keepdim=True)
            value = token.item()
            generated.append(value)
            if stop and value == model.config.eos_token_id:
                break
            history = torch.cat([history, token], dim=1)
        return generated

    def forced_logits(history, tokens):
        sequence = torch.cat([history, torch.tensor([tokens], device="cuda")], dim=1)
        logits = model(sequence, use_cache=False).logits[0].float()
        return logits[history.shape[1] - 1 : sequence.shape[1] - 1]

    result = {}
    with torch.inference_mode():
        generated = greedy(prefix, max_new_tokens, True)
        if forced:
            # Top BF16 logit minus the logit of each forced (native) token.
            logits = forced_logits(prefix, forced)
            chosen = logits.gather(1, torch.tensor(forced, device="cuda")[:, None])[:, 0]
            result["gaps"] = (logits.max(-1).values - chosen).tolist()
        if teacher:
            teacher_prompt, count = teacher
            teacher_ids = tokenizer(teacher_prompt, return_tensors="pt").input_ids.to("cuda")
            continuation = greedy(teacher_ids, count, False)
            log_probs = torch.log_softmax(forced_logits(teacher_ids, continuation), -1)
            result["teacher_forced"] = {
                "prompt_ids": teacher_ids[0].tolist(),
                "tokens": continuation,
                "log_probs": log_probs.cpu(),
            }
    return generated, tokenizer.decode(generated, skip_special_tokens=True), result


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_kl(bundle, teacher):
    """Mean KL(Transformers BF16 || engine) along the teacher-forced continuation.

    The bundle's step engine runs like the native runtime: one token per step, with the
    convolution, recurrent and KV state outputs copied back to the inputs after each step.
    """
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle, "engine.plan")
    )
    assert engine is not None
    context = engine.create_execution_context()
    dtypes = {trt.float32: torch.float32, trt.bfloat16: torch.bfloat16, trt.int32: torch.int32}
    names = [engine.get_tensor_name(index) for index in range(engine.num_io_tensors)]
    buffers = {
        name: torch.zeros(
            tuple(engine.get_tensor_shape(name)),
            dtype=dtypes[engine.get_tensor_dtype(name)],
            device="cuda",
        )
        for name in names
    }
    copies = [
        (buffers[name[len("next_") :]], buffers[name]) for name in names if name.startswith("next_")
    ]
    for name, tensor in buffers.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    rows = []
    sequence = teacher["prompt_ids"] + teacher["tokens"][:-1]
    for position, token in enumerate(sequence):
        buffers["token"].fill_(token)
        buffers["position"].fill_(position)
        assert context.execute_async_v3(stream.cuda_stream)
        for state, update in copies:
            state.copy_(update)
        if position >= len(teacher["prompt_ids"]) - 1:
            rows.append(buffers["logits"].reshape(-1).clone())
    actual = torch.log_softmax(torch.stack(rows), -1)
    expected = teacher["log_probs"].cuda()
    assert torch.isfinite(actual).all()
    return float((expected.exp() * (expected - actual)).sum(-1).mean())


def _matches_expected_answer(case, output):
    answer = case["expected_answer"].casefold()
    text = output["text"].strip().casefold()
    if "eos_token_id" not in case:
        return text.partition(".")[0].strip() == answer
    return (
        bool(output["token_ids"])
        and output["token_ids"][-1] == case["eos_token_id"]
        and text.removesuffix(".").strip() == answer
    )


def _record_parity(tmp_path, case, native, reference, quantized_checks=None):
    paths = [tmp_path / "native.json", tmp_path / "reference.json"]
    for path, output in zip(paths, (native, reference), strict=True):
        path.write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
    checks = []
    for name in () if quantized_checks else ("token_ids", "text"):
        equal = native[name] == reference[name]
        checks.append(
            {
                "name": name,
                "label": f"Exact {name.replace('_', ' ')} match",
                "scope": "independent_reference",
                "operator": "==",
                "actual": int(equal),
                "expected": 1,
                "passed": equal,
            }
        )
    for name, label, actual, expected in quantized_checks or ():
        checks.append(
            {
                "name": name,
                "label": label,
                "scope": "independent_reference",
                "operator": "<=",
                "actual": actual,
                "expected": expected,
                "passed": actual <= expected,
            }
        )
    for label, output in (("Native", native), ("Reference", reference)):
        correct = _matches_expected_answer(case, output)
        checks.append(
            {
                "name": f"{label.lower()}_expected_answer",
                "label": f"{label} answer matches {case['expected_answer']}",
                "scope": "contract",
                "operator": "==",
                "actual": correct,
                "expected": True,
                "passed": correct,
            }
        )
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": paths[0],
            "reference": paths[1],
            "checks": checks,
        },
    )


@pytest.mark.e2e
@pytest.mark.parametrize("case_name", _CASES)
def test_e2e(case_name, request, tmp_path):
    _require_case(request, case_name)
    manifest, case = _CASES[case_name]
    quantized = manifest.get("quantization") not in (None, "none")
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(case["prompt"], encoding="utf-8")
    prompt = prompt_file.read_text(encoding="utf-8")
    chat = case.get("use_chat_template", False)
    record_evidence(
        "inputs", {"prompt": prompt, "prompt_file": prompt_file, "use_chat_template": chat}
    )
    checkpoint, bundle = request.getfixturevalue("artifacts")(manifest)
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    command = [
        str(binary),
        "run",
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        "--task",
        manifest["task"],
        "--prompt",
        prompt,
        "--max-new-tokens",
        str(case["max_new_tokens"]),
        "--set",
        f"use_chat_template={str(chat).lower()}",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, completed.stderr
    output = json.loads(completed.stdout)
    native_ids = output["token_ids"]
    native_text = output["text"]
    teacher = (case["teacher_forced_prompt"], case["teacher_forced_tokens"]) if quantized else None
    reference_ids, reference_text, extra = _reference(
        checkpoint,
        prompt,
        case["max_new_tokens"],
        chat,
        forced=native_ids if quantized else None,
        teacher=teacher,
    )
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    native = {"token_ids": native_ids, "text": native_text}
    reference = {"token_ids": reference_ids, "text": reference_text}
    if quantized:
        thresholds = json.loads(
            (_DIR / "thresholds" / f"{case_name}.json").read_text(encoding="utf-8")
        )["threshold_overrides"]
        gaps = extra["gaps"]
        largest_gap = max(gaps) if gaps else float("inf")
        kl = _engine_kl(bundle, extra["teacher_forced"])
        record_evidence("teacher_forced", {"kl_mean": kl, "gaps": gaps})
        _record_parity(
            tmp_path,
            case,
            native,
            reference,
            [
                (
                    "largest_gap",
                    "Largest BF16 logit gap of a native token",
                    largest_gap,
                    thresholds["near_tie_logit_tolerance"],
                ),
                (
                    "teacher_forced_kl",
                    "Engine KL to BF16 on a teacher-forced continuation",
                    kl,
                    thresholds["teacher_forced_kl_mean"],
                ),
            ],
        )
        assert gaps and largest_gap <= thresholds["near_tie_logit_tolerance"], {"gaps": gaps}
        assert kl <= thresholds["teacher_forced_kl_mean"], {"teacher_forced_kl_mean": kl}
    else:
        _record_parity(tmp_path, case, native, reference)
        assert native_ids == reference_ids
        assert native_text == reference_text
        assert _matches_expected_answer(case, reference)
    assert _matches_expected_answer(case, native)
