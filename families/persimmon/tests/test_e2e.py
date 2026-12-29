# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline CausalLM parity through CLI, C, and C++.

The BF16 bundle must reproduce the Transformers FP32 greedy tokens exactly. A quantized
bundle (``quantization`` in its manifest) must give the expected answer; Transformers FP32,
forced through the native tokens, must rank each of them within ``near_tie_logit_tolerance``
of its top logit; and the bundle's engine, teacher-forced along a Transformers greedy
continuation, must stay within ``teacher_forced_kl_mean`` (``thresholds/<case>.json``).
"""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence
from families.persimmon.tests.test_tokenizer import reference_prompt_ids, tokenizer_parity

ROOT = Path(__file__).parent
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
]
MANIFEST = next(manifest for manifest in MANIFESTS if manifest["name"] == "persimmon-8b-base")
CASES = {case["name"]: case for manifest in MANIFESTS for case in manifest["testcases"]}
OWNER = {case["name"]: manifest for manifest in MANIFESTS for case in manifest["testcases"]}


def _selection(config, flag):
    return {
        name.strip()
        for value in config.getoption(flag)
        for name in value.split(",")
        if name.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _selection(config, "--e2e-model")
    cases = _selection(config, "--e2e-testcase")
    if selection_file := config.getoption("--e2e-models-file"):
        models.update(
            line.strip()
            for line in Path(selection_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    family_selected = MANIFEST["family"] in models
    selected = [
        name
        for name in CASES
        if (not models or family_selected or name in models or OWNER[name]["name"] in models)
        and (not cases or name in cases)
    ]
    if (
        family_selected or any(name.startswith("persimmon-") for name in (cases | models))
    ) and not selected:
        raise pytest.UsageError("Persimmon selection matched no testcase")
    if cases and not selected and not models:
        selected = [None]
    metafunc.parametrize("case_name", selected)


@pytest.fixture(scope="module")
def checkpoint():
    from huggingface_hub import snapshot_download

    assert MANIFEST["trust_remote_code"] is False
    return Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    """Build each manifest's bundle once, on first use."""
    from tensorrt_model_connect import BuildRequest, build

    built = {}

    def bundle(manifest):
        if manifest["name"] in built:
            return built[manifest["name"]]
        assert (manifest["hf_id"], manifest["hf_revision"]) == (
            MANIFEST["hf_id"],
            MANIFEST["hf_revision"],
        )
        executable = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_persimmon_tokenizer_probe"
        with evidence_stage("tokenizer"):
            subprocess.run(
                [sys.executable, str(ROOT / "check_tokenizer_native.py"), str(executable)],
                check=True,
                timeout=60,
            )
            tokenizer_parity(executable, checkpoint / "tokenizer.model")
        output = tmp_path_factory.mktemp(manifest["name"]) / manifest["bundle"]
        with evidence_stage("build"):
            build(
                BuildRequest(
                    model_dir=checkpoint,
                    output_path=output,
                    family=manifest["family"],
                    task=manifest["task"],
                    precision=manifest["precision"],
                    quantization=manifest.get("quantization"),
                    max_sequence_length=manifest["max_sequence_length"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                )
            )
        built[manifest["name"]] = output
        return output

    return bundle


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from sentencepiece import SentencePieceProcessor
    from transformers import PersimmonConfig, PersimmonForCausalLM

    tokenizer = SentencePieceProcessor(model_file=str(checkpoint / "tokenizer.model"))
    raw = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    config = PersimmonConfig.from_dict(raw)
    assert config.rope_parameters["rope_theta"] == raw["rope_theta"]
    assert config.rope_parameters["partial_rotary_factor"] == 0.5
    model, diagnostics = PersimmonForCausalLM.from_pretrained(
        checkpoint,
        config=config,
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
        output_loading_info=True,
    )
    assert not any(
        diagnostics.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys")
    )
    return model.eval(), tokenizer


def _reference_answer(reference, prompt_path, maximum):
    import torch

    model, tokenizer = reference
    config = model.config
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        model.to("cuda")
        prompt = prompt_path.read_bytes().decode("utf-8")
        ids = reference_prompt_ids(tokenizer, prompt, config.bos_token_id)
        source = torch.tensor([ids], device="cuda")
        with torch.inference_mode():
            result = model.generate(
                input_ids=source,
                attention_mask=torch.ones_like(source),
                do_sample=False,
                pad_token_id=config.eos_token_id,
                max_new_tokens=maximum,
            )
        tokens = result[0, len(ids) :].tolist()
        text = tokenizer.decode(
            [item for item in tokens if item not in {config.eos_token_id, tokenizer.unk_id()}]
        )
        return {"token_ids": tokens, "text": text}
    finally:
        model.to("cpu")
        torch.cuda.empty_cache()
        torch.set_float32_matmul_precision(previous)


def _forced_reference(reference, prompt_path, forced, case):
    """FP32 logit gaps of the native tokens and a teacher-forced continuation with its log-probabilities.

    The gap of a token is the top logit minus its logit, the model forced through the preceding
    native tokens. The continuation is the greedy answer of ``teacher_forced_tokens`` tokens to
    ``teacher_forced_prompt``.
    """
    import torch

    model, tokenizer = reference
    config = model.config
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        model.to("cuda")

        def forced_logits(prompt_ids, tokens):
            sequence = torch.tensor([prompt_ids + tokens], device="cuda")
            with torch.inference_mode():
                logits = model(input_ids=sequence).logits[0]
            return logits[len(prompt_ids) - 1 : len(prompt_ids) - 1 + len(tokens)].float()

        ids = reference_prompt_ids(
            tokenizer, prompt_path.read_bytes().decode("utf-8"), config.bos_token_id
        )
        logits = forced_logits(ids, forced)
        chosen = logits.gather(1, torch.tensor(forced, device="cuda")[:, None])[:, 0]
        gaps = (logits.max(-1).values - chosen).tolist()
        teacher_ids = reference_prompt_ids(
            tokenizer, case["teacher_forced_prompt"], config.bos_token_id
        )
        source = torch.tensor([teacher_ids], device="cuda")
        with torch.inference_mode():
            result = model.generate(
                input_ids=source,
                attention_mask=torch.ones_like(source),
                do_sample=False,
                pad_token_id=config.eos_token_id,
                max_new_tokens=case["teacher_forced_tokens"],
                min_new_tokens=case["teacher_forced_tokens"],
            )
        tokens = result[0, len(teacher_ids) :].tolist()
        log_probs = torch.log_softmax(forced_logits(teacher_ids, tokens), -1)
        return gaps, {"prompt_ids": teacher_ids, "tokens": tokens, "log_probs": log_probs}
    finally:
        model.to("cpu")
        torch.cuda.empty_cache()
        torch.set_float32_matmul_precision(previous)


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_kl(bundle, teacher):
    """Mean KL(Transformers FP32 || engine) along the teacher-forced continuation.

    The bundle's engine runs like the native runtime: host embeddings, RoPE tables and the
    causal mask per launch, prompt chunks of ``prefill_rows``, and the new K/V rows copied
    behind the cache.
    """
    import tensorrt as trt
    import torch

    config = json.loads(_read_section(bundle, "runtime.json"))
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle, "decoder.plan")
    )
    table = torch.frombuffer(
        bytearray(_read_section(bundle, "embeddings.bf16")), dtype=torch.bfloat16
    )
    heads, head_dim, rotary = config["heads"], config["head_dim"], config["rotary"]
    capacity, rows = config["capacity"], config["prefill_rows"]
    table = table.view(config["vocab"], heads * head_dim).cuda()
    context = engine.create_execution_context()
    stream = torch.cuda.Stream()
    caches = {
        f"cache_{kind}_{layer}": torch.zeros(
            heads, capacity, head_dim, dtype=torch.bfloat16, device="cuda"
        )
        for layer in range(config["layers"])
        for kind in ("k", "v")
    }
    frequencies = 1.0 / config["theta"] ** (
        torch.arange(0, rotary // 2, dtype=torch.float32) * 2 / rotary
    )
    logits = torch.empty(1, config["vocab"], dtype=torch.float32, device="cuda")
    position = 0

    def step(ids):
        nonlocal position
        count = len(ids)
        phase = (
            torch.arange(position, position + count, dtype=torch.float32)[:, None]
            * frequencies[None, :]
        )
        mask = torch.zeros(1, count, capacity + count, dtype=torch.int32)
        mask[0, :, :position] = 1
        mask[0, :, capacity:] = torch.tril(torch.ones(count, count, dtype=torch.int32))
        tensors = {
            "embeddings": table[torch.tensor(ids, device="cuda")].contiguous(),
            "rope_cos": torch.cat([phase.cos(), phase.cos()], 1).cuda(),
            "rope_sin": torch.cat([phase.sin(), phase.sin()], 1).cuda(),
            "causal_mask": mask.cuda(),
        }
        presents = {
            f"present_{name[len('cache_') :]}": torch.empty(
                heads, count, head_dim, dtype=torch.bfloat16, device="cuda"
            )
            for name in caches
        }
        for name, tensor in tensors.items():
            context.set_input_shape(name, tuple(tensor.shape))
        for name, tensor in {**tensors, **caches, **presents, "logits": logits}.items():
            context.set_tensor_address(name, tensor.data_ptr())
        stream.wait_stream(torch.cuda.current_stream())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        for name, cache in caches.items():
            cache[:, position : position + count] = presents[f"present_{name[len('cache_') :]}"]
        position += count
        return torch.log_softmax(logits.reshape(-1), -1)

    prompt, tokens = teacher["prompt_ids"], teacher["tokens"]
    for start in range(0, len(prompt), rows):
        log_probs = [step(prompt[start : start + rows])]
    for token in tokens[:-1]:
        log_probs.append(step([token]))
    actual = torch.stack(log_probs)
    expected = teacher["log_probs"].cuda()
    assert torch.isfinite(actual).all()
    return float((expected.exp() * (expected - actual)).sum(-1).mean())


def _native(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=900, check=False)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _compare(metric, actual, expected):
    return {
        "name": metric,
        "scope": "independent_reference",
        "actual": int(actual == expected),
        "operator": "==",
        "expected": 1,
        "passed": actual == expected,
    }


def _answer_matches(text, expected):
    return text.strip().rstrip(".,").casefold() == expected.casefold()


@pytest.mark.gpu
@pytest.mark.trt
def test_e2e(case_name, request, tmp_path):
    if case_name is None:
        requested = _selection(request.config, "--e2e-testcase")
        collected = set()
        for item in request.session.items:
            params = getattr(getattr(item, "callspec", None), "params", {})
            candidate = params.get("case_name")
            if isinstance(candidate, str):
                collected.add(candidate)
        if not requested & collected:
            pytest.fail(f"No collected E2E testcase matches {sorted(requested)}")
        pytest.skip("The selected testcase belongs to another collected family")
    case = CASES[case_name]
    manifest = OWNER[case_name]
    quantized = manifest.get("quantization") not in (None, "none")
    bundle = request.getfixturevalue("bundles")(manifest)
    authored_prompt = ROOT / "data" / case["input_fixture"]
    prompt_path = tmp_path / authored_prompt.name
    # The final newline terminates the fixture file. The retained case input
    # starts the model continuation immediately after the prompt text.
    prompt_path.write_bytes(authored_prompt.read_bytes().removesuffix(b"\n"))
    prompt = prompt_path.read_bytes().decode("utf-8")
    maximum = str(case["max_new_tokens"])
    record_evidence(
        "inputs", {"prompt": prompt, "prompt_file": prompt_path, "max_new_tokens": int(maximum)}
    )
    record_evidence("checkpoint", {"id": manifest["hf_id"], "revision": manifest["hf_revision"]})
    runtime = os.environ["TRTMC_RUNTIME_ROOT"]
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    args = [str(bundle), runtime, str(prompt_path), maximum]
    with evidence_stage("native"):
        native = _native(
            [
                os.environ["TRTMC_BINARY"],
                "run",
                str(bundle),
                "--runtime-root",
                runtime,
                "--prompt",
                prompt,
                "--max-new-tokens",
                maximum,
            ]
        )
        if not quantized:
            sdk_cpp = _native([str(native_build / "test_persimmon_sdk_cpp"), *args])
            sdk_c = _native([str(native_build / "test_persimmon_sdk_c"), *args])
    record_evidence("native", native)
    if quantized:
        thresholds = json.loads((ROOT / "thresholds" / f"{case_name}.json").read_text())[
            "threshold_overrides"
        ]
        with evidence_stage("reference"):
            gaps, teacher = _forced_reference(
                request.getfixturevalue("reference"), prompt_path, native["token_ids"], case
            )
        with evidence_stage("compare"):
            kl = _engine_kl(bundle, teacher)
        record_evidence("teacher_forced", {"kl_mean": kl, "gaps": gaps})
        largest_gap = max(gaps) if gaps else float("inf")
        checks = [
            _compare(
                "native_answer", _answer_matches(native["text"], case["expected_answer"]), True
            ),
            {
                "name": "largest_gap",
                "scope": "independent_reference",
                "actual": largest_gap,
                "operator": "<=",
                "expected": thresholds["near_tie_logit_tolerance"],
                "passed": largest_gap <= thresholds["near_tie_logit_tolerance"],
            },
            {
                "name": "teacher_forced_kl",
                "scope": "independent_reference",
                "actual": kl,
                "operator": "<=",
                "expected": thresholds["teacher_forced_kl_mean"],
                "passed": kl <= thresholds["teacher_forced_kl_mean"],
            },
        ]
        native_path = tmp_path / "native.json"
        native_path.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
        record_evidence(
            "reference_comparison",
            {
                "label": "Quantized Persimmon continuation",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_path,
                "checks": checks,
            },
        )
        assert all(check["passed"] for check in checks), (checks, native)
        return
    with evidence_stage("reference"):
        reference = _reference_answer(
            request.getfixturevalue("reference"), prompt_path, int(maximum)
        )
    record_evidence(
        "reference", {"reference_ids": reference["token_ids"], "reference_text": reference["text"]}
    )
    native_path, reference_path = tmp_path / "native.json", tmp_path / "reference.json"
    native_path.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(json.dumps(reference, ensure_ascii=False), encoding="utf-8")
    expected = case["expected_answer"]
    checks = [
        _compare("cli_tokens", native["token_ids"], reference["token_ids"]),
        _compare("cli_text", native["text"], reference["text"]),
        _compare("cpp_tokens", sdk_cpp["token_ids"], reference["token_ids"]),
        _compare("cpp_text", sdk_cpp["text"], reference["text"]),
        _compare("c_tokens", sdk_c, reference["token_ids"]),
        _compare("native_answer", _answer_matches(native["text"], expected), True),
        _compare("reference_answer", _answer_matches(reference["text"], expected), True),
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy Persimmon continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": checks,
        },
    )
    assert all(check["passed"] for check in checks), (checks, native, reference, sdk_cpp, sdk_c)
