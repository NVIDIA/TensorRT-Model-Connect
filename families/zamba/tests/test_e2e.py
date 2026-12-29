# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Zamba-7B-v1 text continuation E2E through the C and C++ public SDKs.

The BF16 bundle must reproduce the Transformers BF16 greedy tokens exactly. The
FP8 bundle (``quantization`` in its manifest) must give the expected answer;
Transformers BF16, forced through the native tokens, must rank each of them
within ``near_tie_logit_tolerance`` of its top logit; and the bundle's engine,
teacher-forced along a Transformers greedy continuation, must stay within
``teacher_forced_kl_mean`` (``thresholds/<case>.json``).
"""

import json
import os
import struct
import subprocess
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/zamba-7b-v1.json").read_text(encoding="utf-8"))
CASE = MANIFEST["testcases"][0]
FP8_MANIFEST = json.loads((ROOT / "manifests/zamba-7b-v1-fp8.json").read_text(encoding="utf-8"))
FP8_CASES = {case["name"]: case for case in FP8_MANIFEST["testcases"]}


def _require_selected(case_name: str, request, manifest: dict = MANIFEST) -> None:
    config = request.config
    testcase_filters = {
        item.strip()
        for value in config.getoption("--e2e-testcase") or ()
        for item in value.split(",")
        if item.strip()
    }
    model_filters = {
        item.strip()
        for value in config.getoption("--e2e-model") or ()
        for item in value.split(",")
        if item.strip()
    }
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not model_filters and not testcase_filters and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("Zamba E2E has no explicit selection")
    if model_filters and not model_filters & {manifest["family"], manifest["name"], case_name}:
        pytest.skip(f"{case_name} was not selected")
    if testcase_filters and case_name not in testcase_filters:
        collected = {
            str(params["case_name"])
            for item in request.session.items
            if (getattr(item, "originalname", "") or "").endswith("e2e")
            and "case_name" in (params := getattr(getattr(item, "callspec", None), "params", {}))
        }
        own_names = {manifest["family"], manifest["name"], case_name}
        if not (testcase_filters & collected) or (model_filters and model_filters <= own_names):
            pytest.fail(
                f"Requested testcase does not match any selected E2E case: {testcase_filters}"
            )
        pytest.skip(f"{case_name} was not selected")


def _native_dir() -> Path:
    raw = os.environ.get("TRTMC_NATIVE_BUILD_DIR") or os.environ.get("TRTMC_RUNTIME_ROOT")
    assert raw, "selected Zamba E2E requires TRTMC_NATIVE_BUILD_DIR or TRTMC_RUNTIME_ROOT"
    build_dir = Path(raw)
    assert build_dir.is_dir(), build_dir
    return build_dir


def _run_json(command: list[str]) -> dict:
    run = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
    assert run.returncode == 0, run.stderr + run.stdout
    # Split on ASCII LF only; Python str.splitlines() also splits on U+2028/U+2029 inside JSON strings.
    return json.loads(run.stdout.strip().split("\n")[-1])


def _reference(directory: Path, prompt: str, count: int) -> tuple[list[int], str, list[int]]:
    import gc

    import torch
    from tokenizers import Tokenizer
    from transformers import AutoConfig, AutoTokenizer, ZambaForCausalLM

    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = None
    inputs = None
    output = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False
        )
        raw_tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        prompt_ids = inputs.input_ids[0].tolist()
        # Verify AutoTokenizer matches tokenizer.json directly (Transformers 5 parity check).
        assert prompt_ids == raw_tok.encode(prompt, add_special_tokens=True).ids

        config = AutoConfig.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False
        )
        config.use_mamba_kernels = False
        model = (
            ZambaForCausalLM.from_pretrained(
                directory,
                config=config,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="eager",
                trust_remote_code=False,
            )
            .to("cuda")
            .eval()
        )
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=count,
                eos_token_id=model.config.eos_token_id,
                pad_token_id=model.config.pad_token_id,
            )
        ids = output[0, inputs.input_ids.shape[1] :].tolist()
        text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        assert text == raw_tok.decode(ids, skip_special_tokens=True)
        return ids, text, prompt_ids
    finally:
        del output, inputs, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


@pytest.mark.parametrize("case_name", [CASE["name"]])
def test_e2e(case_name: str, request, tmp_path: Path) -> None:
    _require_selected(case_name, request)

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download

    from tensorrt_model_connect import BuildRequest, build
    from tensorrt_model_connect.model_support import load_model_metadata, resolve_family

    assert MANIFEST["trust_remote_code"] is False
    assert torch.cuda.is_available(), "Zamba E2E requires a CUDA GPU"
    native_dir = _native_dir()
    runtime = Path(os.environ.get("TRTMC_RUNTIME_ROOT", native_dir))
    assert (runtime / "libtrtmc_model_zamba.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()

    with evidence_stage("checkpoint"):
        checkpoint = Path(
            snapshot_download(
                repo_id=MANIFEST["hf_id"],
                revision=MANIFEST["hf_revision"],
                local_files_only=True,
                allow_patterns=["*.json", "*.safetensors"],
            )
        )
        assert resolve_family(load_model_metadata(checkpoint))[0] == "zamba"
    record_evidence("checkpoint", {"id": MANIFEST["hf_id"], "revision": MANIFEST["hf_revision"]})

    fixture = ROOT / "data" / CASE["input_fixture"]
    prompt = fixture.read_bytes().decode("utf-8")
    count = CASE["max_new_tokens"]
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=bundle,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )

    with evidence_stage("reference"):
        reference_ids, reference_text, prompt_ids = _reference(checkpoint, prompt, count)
    token_file = tmp_path / "prompt_ids.bin"
    np.asarray(prompt_ids, dtype=np.int32).tofile(token_file)
    record_evidence(
        "inputs",
        {
            "prompt": prompt,
            "prompt_file": fixture,
            "prompt_token_ids": prompt_ids,
            "prompt_tokens_file": token_file,
        },
    )

    config = f"max_new_tokens={count}"
    cpp = [
        str(native_dir / "test_zamba_sdk_cpp"),
        str(bundle),
        str(runtime),
        "text-file",
        str(fixture),
        config,
    ]
    c = [
        str(native_dir / "test_zamba_sdk_c"),
        str(bundle),
        str(runtime),
        "tokens",
        str(token_file),
        config,
    ]
    with evidence_stage("runtime"):
        record_evidence("commands", {"argv": cpp})
        native_text_result = _run_json(cpp)
        record_evidence("commands", {"argv": c})
        native_token_result = _run_json(c)

    record_evidence("native", native_text_result)
    record_evidence("native_token_sdk", native_token_result)
    record_evidence(
        "reference",
        {
            "mode": "hf_transformers",
            "reference_ids": reference_ids,
            "reference_text": reference_text,
        },
    )
    record_evidence("thresholds", {"token_ids": "exact", "text": "exact"})
    reference_path = tmp_path / "transformers-reference.json"
    reference_path.write_text(
        json.dumps({"token_ids": reference_ids, "text": reference_text}), encoding="utf-8"
    )
    for sdk, result in (
        ("C++ text input", native_text_result),
        ("C token input", native_token_result),
    ):
        path = tmp_path / ("native-text.json" if sdk.startswith("C++") else "native-tokens.json")
        path.write_text(json.dumps(result), encoding="utf-8")
        comparisons = (
            ("token_ids", result["token_ids"] == reference_ids),
            ("decoded_text", result["text"] == reference_text),
        )
        record_evidence(
            "reference_comparison",
            {
                "label": sdk,
                "scope": "independent_reference",
                "enforced": True,
                "native": path,
                "reference": reference_path,
                "checks": [
                    {
                        "name": name,
                        "label": label,
                        "scope": "independent_reference",
                        "actual": int(matches),
                        "operator": "==",
                        "expected": 1,
                        "passed": matches,
                    }
                    for (name, matches), label in zip(
                        comparisons, ("Exact token IDs", "Exact decoded text"), strict=True
                    )
                ],
            },
        )
    with evidence_stage("comparison"):
        assert native_text_result["token_ids"] == reference_ids
        assert native_text_result["text"] == reference_text
        assert native_token_result["token_ids"] == reference_ids
        assert native_token_result["text"] == reference_text


def _read_section(bundle: Path, name: str) -> bytes:
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_logits(bundle: Path, token_ids: list[int]):
    """Logits after each of ``token_ids``, from the bundle's engine run like the native runtime.

    One token per step; the KV caches are updated in place, the Mamba states
    move from the present outputs to the next step's inputs, and attention
    reads the valid rows rounded up to 32.
    """
    import tensorrt as trt
    import torch

    config = json.loads(_read_section(bundle, "runtime.json"))
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle, "engine.plan")
    )
    context = engine.create_execution_context()
    stream = torch.cuda.Stream()
    capacity = config["capacity"]
    assert len(token_ids) <= capacity

    def zeros(shape, dtype):
        return torch.zeros(shape, dtype=dtype, device="cuda")

    kv_shape = (1, config["kv_heads"], capacity, config["head_dim"])
    conv_shape = (config["conv_dim"], config["d_conv"])
    ssm_shape = (config["mamba_heads"], config["mamba_headdim"], config["d_state"])
    tensors = {}
    for hybrid in range(config["hybrid_layers"]):
        for kind in ("k", "v"):
            tensors[f"cache_{kind}_{hybrid}"] = zeros(kv_shape, torch.bfloat16)
            tensors[f"present_{kind}_{hybrid}"] = tensors[f"cache_{kind}_{hybrid}"]
    states = []
    for layer in range(config["layers"]):
        states.append((f"conv_state_{layer}", f"present_conv_{layer}", conv_shape, torch.bfloat16))
        states.append((f"ssm_state_{layer}", f"present_ssm_{layer}", ssm_shape, torch.float32))
    for name, present, shape, dtype in states:
        tensors[name], tensors[present] = zeros(shape, dtype), zeros(shape, dtype)
    tensors["logits"] = zeros((1, config["vocab_size"]), torch.float32)
    rows = []
    for position, token in enumerate(token_ids):
        valid = position + 1
        tensors.update(
            token_id=torch.tensor([token], dtype=torch.int32, device="cuda"),
            cache_write_indices=torch.tensor([position], dtype=torch.int32, device="cuda"),
            key_value_lengths=torch.tensor([valid], dtype=torch.int32, device="cuda"),
            key_positions=torch.arange(
                min((valid + 31) // 32 * 32, capacity), dtype=torch.int32, device="cuda"
            ),
        )
        context.set_input_shape("key_positions", tuple(tensors["key_positions"].shape))
        for name, tensor in tensors.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        stream.wait_stream(torch.cuda.current_stream())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        rows.append(tensors["logits"][0].clone())
        for name, present, _, _ in states:
            tensors[name], tensors[present] = tensors[present], tensors[name]
    return torch.stack(rows)


def _quantized_reference(directory: Path, forced: list[tuple[list[int], list[int]]], teacher):
    """Transformers BF16 logit gaps of the native tokens and a teacher-forced continuation.

    ``forced`` holds (prompt ids, native ids): the gap of a native token is the
    top logit minus its logit, the model forced through the preceding tokens.
    ``teacher`` (prompt ids, token count) adds a greedy continuation of that
    length (EOS suppressed) with its log-probabilities.
    """
    import gc

    import torch
    from transformers import AutoConfig, ZambaForCausalLM

    config = AutoConfig.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    config.use_mamba_kernels = False
    model = None
    try:
        model = (
            ZambaForCausalLM.from_pretrained(
                directory,
                config=config,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="eager",
                trust_remote_code=False,
            )
            .to("cuda")
            .eval()
        )

        def full_logits(token_ids: list[int], reference=model):
            return reference(torch.tensor([token_ids], device="cuda")).logits[0].float()

        with torch.inference_mode():
            gaps = []
            for prompt_ids, native in forced:
                start = len(prompt_ids) - 1
                logits = full_logits(prompt_ids + native)[start : start + len(native)]
                chosen = logits.gather(1, torch.tensor(native, device="cuda")[:, None])[:, 0]
                gaps.append((logits.max(-1).values - chosen).tolist())
            prompt_ids, count = teacher
            tokens: list[int] = []
            for _ in range(count):
                logits = full_logits(prompt_ids + tokens)[-1]
                logits[config.eos_token_id] = float("-inf")
                tokens.append(int(torch.argmax(logits).item()))
            start = len(prompt_ids) - 1
            logits = full_logits(prompt_ids + tokens)[start : start + count]
            log_probs = torch.log_softmax(logits, -1).cpu()
        return gaps, {"prompt_ids": prompt_ids, "tokens": tokens, "log_probs": log_probs}
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@pytest.mark.parametrize("case_name", sorted(FP8_CASES))
def test_quantized_e2e(case_name: str, request, tmp_path: Path) -> None:
    _require_selected(case_name, request, FP8_MANIFEST)
    case = FP8_CASES[case_name]

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    from tensorrt_model_connect import BuildRequest, build

    assert FP8_MANIFEST["trust_remote_code"] is False
    assert (FP8_MANIFEST["hf_id"], FP8_MANIFEST["hf_revision"]) == (
        MANIFEST["hf_id"],
        MANIFEST["hf_revision"],
    )
    assert torch.cuda.is_available(), "Zamba E2E requires a CUDA GPU"
    native_dir = _native_dir()
    runtime = Path(os.environ.get("TRTMC_RUNTIME_ROOT", native_dir))
    assert (runtime / "libtrtmc_model_zamba.so").is_file()

    with evidence_stage("checkpoint"):
        checkpoint = Path(
            snapshot_download(
                repo_id=FP8_MANIFEST["hf_id"],
                revision=FP8_MANIFEST["hf_revision"],
                local_files_only=True,
                allow_patterns=["*.json", "*.safetensors"],
            )
        )
    record_evidence(
        "checkpoint", {"id": FP8_MANIFEST["hf_id"], "revision": FP8_MANIFEST["hf_revision"]}
    )
    raw_tok = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    fixture = ROOT / "data" / case["input_fixture"]
    prompt = fixture.read_bytes().decode("utf-8")
    prompt_ids = raw_tok.encode(prompt, add_special_tokens=True).ids
    teacher_ids = raw_tok.encode(case["teacher_forced_prompt"], add_special_tokens=True).ids
    token_file = tmp_path / "prompt_ids.bin"
    np.asarray(prompt_ids, dtype=np.int32).tofile(token_file)
    record_evidence(
        "inputs",
        {
            "prompt": prompt,
            "prompt_file": fixture,
            "prompt_token_ids": prompt_ids,
            "teacher_forced_prompt": case["teacher_forced_prompt"],
            "teacher_forced_tokens": case["teacher_forced_tokens"],
        },
    )

    bundle = tmp_path / FP8_MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=bundle,
                family=FP8_MANIFEST["family"],
                task=FP8_MANIFEST["task"],
                precision=FP8_MANIFEST["precision"],
                quantization=FP8_MANIFEST["quantization"],
                max_sequence_length=FP8_MANIFEST["max_sequence_length"],
                tensor_parallel_size=FP8_MANIFEST["tensor_parallel_size"],
            )
        )

    config = f"max_new_tokens={case['max_new_tokens']}"
    commands = (
        [str(native_dir / "test_zamba_sdk_cpp"), str(bundle), str(runtime), "text-file"]
        + [str(fixture), config],
        [str(native_dir / "test_zamba_sdk_c"), str(bundle), str(runtime), "tokens"]
        + [str(token_file), config],
    )
    with evidence_stage("runtime"):
        natives = []
        for command in commands:
            record_evidence("commands", {"argv": command})
            natives.append(_run_json(command))
    with evidence_stage("reference"):
        gaps, teacher = _quantized_reference(
            checkpoint,
            [(prompt_ids, native["token_ids"]) for native in natives],
            (teacher_ids, case["teacher_forced_tokens"]),
        )
    with evidence_stage("compare"):
        actual = torch.log_softmax(
            _engine_logits(bundle, teacher["prompt_ids"] + teacher["tokens"][:-1]), -1
        )[len(teacher["prompt_ids"]) - 1 :]
        expected = teacher["log_probs"].cuda()
        finite = bool(torch.isfinite(actual).all())
        kl = (
            float((expected.exp() * (expected - actual)).sum(-1).mean()) if finite else float("inf")
        )

    thresholds = json.loads(
        (ROOT / "thresholds" / f"{case_name}.json").read_text(encoding="utf-8")
    )["threshold_overrides"]
    flat_gaps = [gap for native_gaps in gaps for gap in native_gaps]
    largest_gap = max(flat_gaps) if flat_gaps else float("inf")
    answers = [native["text"] for native in natives]
    answered = int(
        natives[0]["token_ids"] == natives[1]["token_ids"]
        and all(answer.strip().startswith(case["expected_answer"]) for answer in answers)
    )
    record_evidence("native", {"text_sdk": natives[0], "token_sdk": natives[1]})
    record_evidence("teacher_forced", {"kl_mean": kl, "gaps": gaps})
    record_evidence(
        "reference",
        {
            "mode": "hf_transformers_bf16",
            "native_token_logit_gaps": gaps,
            "teacher_forced_tokens": teacher["tokens"],
        },
    )
    native_path = tmp_path / "native_fp8.json"
    reference_path = tmp_path / "reference_bf16.json"
    native_path.write_text(json.dumps(natives, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(
        json.dumps({"gaps": gaps, "teacher_forced_tokens": teacher["tokens"]}), encoding="utf-8"
    )
    scope = "independent_reference"
    checks = (
        (
            "expected_answer",
            "C++ text and C token SDKs give the expected answer",
            answered,
            "==",
            1,
        ),
        (
            "largest_gap",
            "Largest BF16 logit gap of a native token",
            largest_gap,
            "<=",
            thresholds["near_tie_logit_tolerance"],
        ),
        (
            "teacher_forced_kl",
            "Engine KL to BF16 on a teacher-forced continuation",
            kl,
            "<=",
            thresholds["teacher_forced_kl_mean"],
        ),
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "FP8 SDK greedy continuation against Transformers BF16 (Zamba-7B-v1)",
            "scope": scope,
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": scope,
                    "actual": actual_value,
                    "operator": operator,
                    "expected": bound,
                    "passed": actual_value == bound if operator == "==" else actual_value <= bound,
                }
                for name, label, actual_value, operator, bound in checks
            ],
        },
    )
    print(f"ZQ answers={answers} largest_gap={largest_gap:.3f} kl={kl:.5f}")
    with evidence_stage("comparison"):
        assert answered, {"answers": answers, "expected": case["expected_answer"]}
        assert flat_gaps and largest_gap <= thresholds["near_tie_logit_tolerance"], {"gaps": gaps}
        assert kl <= thresholds["teacher_forced_kl_mean"], {"teacher_forced_kl_mean": kl}
