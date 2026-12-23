# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned AFM-4.5B text continuation through the public C++ SDK.

The BF16 bundle must reproduce the Transformers BF16 greedy tokens exactly. A
quantized bundle (``quantization`` in its manifest) must give tokens that
Transformers BF16, forced through them, ranks within ``near_tie_logit_tolerance``
of its top logit, and the bundle's engine, teacher-forced along a Transformers
greedy continuation, must stay within ``teacher_forced_kl_mean``
(``thresholds/<case>.json``).
"""

import json
import os
import struct
import subprocess
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
]
# The BF16 manifest names the checkpoint; every manifest pins the same one.
MANIFEST = next(m for m in MANIFESTS if m["name"] == "afm-4.5b")
assert all(
    (m["hf_id"], m["hf_revision"]) == (MANIFEST["hf_id"], MANIFEST["hf_revision"])
    for m in MANIFESTS
)
CASES = {case["name"]: (m, case) for m in MANIFESTS for case in m["testcases"]}


def _require_selected(case_name, request):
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
        pytest.skip("Arcee E2E has no explicit selection")
    manifest = CASES[case_name][0] if case_name in CASES else MANIFEST
    if not model_filters & {manifest["family"], manifest["name"], case_name} and model_filters:
        collected = set()
        for item in request.session.items:
            if not (getattr(item, "originalname", "") or "").endswith("e2e"):
                continue
            collected.add(item.path.parent.parent.name)
            collected.update(
                value
                for value in getattr(getattr(item, "callspec", None), "params", {}).values()
                if isinstance(value, str)
            )
        if not model_filters & collected:
            pytest.fail(f"Requested model does not match any collected E2E case: {model_filters}")
        pytest.skip(f"{case_name} was not selected")
    if testcase_filters and case_name not in testcase_filters:
        collected_cases = {
            str(params["case_name"])
            for item in request.session.items
            if (getattr(item, "originalname", "") or "").endswith("e2e")
            and "case_name" in (params := getattr(getattr(item, "callspec", None), "params", {}))
        }
        if model_filters or not testcase_filters & collected_cases:
            pytest.fail(
                f"Requested testcase does not match any selected E2E case: {testcase_filters}"
            )
        pytest.skip(f"{case_name} was not selected")


def _checkpoint_directory():
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(
        MANIFEST["hf_id"], "config.json", revision=MANIFEST["hf_revision"]
    )
    assert isinstance(cached, str), f"Missing pinned local checkpoint {MANIFEST['hf_id']}"
    return Path(cached).parent


def _native_dir():
    raw = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    assert raw, "selected Arcee E2E requires TRTMC_NATIVE_BUILD_DIR"
    build_dir = Path(raw)
    assert build_dir.is_dir(), build_dir
    return build_dir


def _reference(directory, prompt, count, case=None, forced=None):
    """Transformers BF16 greedy ids and text; for a quantized case also the reference data.

    With ``forced`` ids the result has their logit gaps (top logit minus the logit of each
    forced token, the model forced through the preceding ones). A case with
    ``teacher_forced_tokens`` also gets the greedy continuation of that length to
    ``teacher_forced_prompt`` and its log-probabilities, for ``_engine_kl``.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    assert inputs.input_ids.shape[1] > 64, "The fixture must exercise chunked prefill"
    model = (
        AutoModelForCausalLM.from_pretrained(
            directory,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=False,
        )
        .to("cuda")
        .eval()
    )

    def forced_logits(prompt_ids, tokens):
        length = prompt_ids.shape[1]
        sequence = torch.tensor([prompt_ids[0].tolist() + tokens], device="cuda")
        return model(input_ids=sequence).logits[0, length - 1 : length - 1 + len(tokens)].float()

    extra = {}
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, use_cache=True, max_new_tokens=count)
        ids = output[0, inputs.input_ids.shape[1] :].tolist()
        if forced:
            logits = forced_logits(inputs.input_ids, forced)
            chosen = logits.gather(1, torch.tensor(forced, device="cuda")[:, None])[:, 0]
            extra["gaps"] = (logits.max(-1).values - chosen).tolist()
        if case is not None and case.get("teacher_forced_tokens"):
            length = case["teacher_forced_tokens"]
            prompt_ids = tokenizer(case["teacher_forced_prompt"], return_tensors="pt").input_ids
            prompt_ids = prompt_ids.to("cuda")
            tokens = model.generate(
                input_ids=prompt_ids,
                attention_mask=torch.ones_like(prompt_ids),
                do_sample=False,
                use_cache=True,
                max_new_tokens=length,
                min_new_tokens=length,
            )[0, prompt_ids.shape[1] :].tolist()
            extra["teacher_forced"] = {
                "prompt_ids": prompt_ids[0].tolist(),
                "tokens": tokens,
                "log_probs": torch.log_softmax(forced_logits(prompt_ids, tokens), -1).cpu(),
            }
    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return ids, text, extra


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_kl(bundle, reference):
    """Mean KL(Transformers BF16 || engine) along the teacher-forced continuation.

    The bundle's engine runs like the native runtime: profile 0 prefills the prompt in
    chunks, profile 1 decodes one row, and the KV cache is updated in place.
    """
    import tensorrt as trt
    import torch

    config = json.loads(_read_section(bundle, "runtime.json"))
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle, "engine.plan")
    )
    stream = torch.cuda.current_stream()
    contexts = []
    for profile in (0, 1):
        context = engine.create_execution_context()
        context.set_optimization_profile_async(profile, stream.cuda_stream)
        contexts.append(context)
    capacity = config["capacity"]
    shape = (1, config["kv_heads"], capacity, config["head_dim"])
    tensors = {}
    for layer in range(config["layers"]):
        for kind in ("k", "v"):
            cache = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
            tensors[f"cache_{kind}_{layer}"] = tensors[f"present_{kind}_{layer}"] = cache
    logits = torch.empty((1, config["vocab_size"]), dtype=torch.float32, device="cuda")
    key_positions = torch.arange(capacity, dtype=torch.int32, device="cuda")
    length = 0

    def step(ids):
        nonlocal length
        rows = len(ids)
        valid = length + rows
        active = min((valid + 31) // 32 * 32, capacity)
        inputs = {
            "token_id": torch.tensor(ids, dtype=torch.int32, device="cuda"),
            "position_id": torch.arange(length, valid, dtype=torch.int32, device="cuda"),
            "cache_write_indices": torch.tensor([length], dtype=torch.int32, device="cuda"),
            "key_value_lengths": torch.tensor([valid], dtype=torch.int32, device="cuda"),
            "key_positions": key_positions[:active],
        }
        context = contexts[0 if rows > 1 else 1]
        for name, tensor in inputs.items():
            context.set_input_shape(name, tuple(tensor.shape))
        for name, tensor in {**inputs, **tensors, "logits": logits}.items():
            context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        length = valid
        return torch.log_softmax(logits.reshape(-1), -1)

    prompt, tokens = reference["prompt_ids"], reference["tokens"]
    for start in range(0, len(prompt), config["chunk"]):
        log_probs = [step(prompt[start : start + config["chunk"]])]
    for token in tokens[:-1]:
        log_probs.append(step([token]))
    actual = torch.stack(log_probs)
    expected = reference["log_probs"].cuda()
    assert torch.isfinite(actual).all()
    return float((expected.exp() * (expected - actual)).sum(-1).mean())


def _native(command):
    run = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
    assert run.returncode == 0, run.stderr + run.stdout
    return json.loads(run.stdout)


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_e2e(case_name, request, tmp_path):
    _require_selected(case_name, request)
    manifest, case = CASES[case_name]
    quantized = manifest.get("quantization") not in (None, "none")

    import torch

    from tensorrt_model_connect import BuildRequest, build

    assert MANIFEST["trust_remote_code"] is False
    assert torch.cuda.is_available(), "selected Arcee E2E requires CUDA"
    build_dir = _native_dir()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert runtime.is_dir()
    consumer = build_dir / "test_arcee_sdk_cpp"
    assert consumer.is_file(), f"Build the test_arcee_sdk_cpp CMake target: {consumer}"
    with evidence_stage("checkpoint"):
        directory = _checkpoint_directory()
    record_evidence("checkpoint", {"id": manifest["hf_id"], "revision": manifest["hf_revision"]})
    prompt_path = ROOT / "data" / case["input_fixture"]
    prompt = json.loads(prompt_path.read_text(encoding="utf-8"))["prompt"]
    record_evidence("inputs", {"prompt": prompt, "prompt_file": prompt_path})

    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=directory,
                output_path=bundle,
                family=manifest["family"],
                task=manifest["task"],
                precision=manifest["precision"],
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                quantization=manifest.get("quantization"),
            )
        )
    with evidence_stage("runtime"):
        native = _native(
            [
                str(consumer),
                str(bundle),
                str(runtime),
                str(prompt_path),
                str(case["max_new_tokens"]),
            ]
        )
    native_ids, native_text = native["token_ids"], native["text"]
    with evidence_stage("reference"):
        reference_ids, reference_text, extra = _reference(
            directory,
            prompt,
            case["max_new_tokens"],
            case if quantized else None,
            native_ids if quantized else None,
        )
    record_evidence("native", native)
    record_evidence(
        "reference",
        {
            "mode": "hf_transformers",
            "reference_ids": reference_ids,
            "reference_text": reference_text,
        },
    )
    native_path, reference_path = tmp_path / "native.json", tmp_path / "reference.json"
    native_path.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(
        json.dumps({"token_ids": reference_ids, "text": reference_text}, ensure_ascii=False),
        encoding="utf-8",
    )
    if quantized:
        thresholds = json.loads((ROOT / "thresholds" / f"{case_name}.json").read_text())
        thresholds = thresholds["threshold_overrides"]
        record_evidence("thresholds", thresholds)
        gaps = extra["gaps"]
        largest_gap = max(gaps)
        with evidence_stage("comparison"):
            kl = _engine_kl(bundle, extra["teacher_forced"])
        record_evidence("teacher_forced", {"kl_mean": kl, "gaps": gaps})
        print(f"arcee {case_name}: largest gap {largest_gap:.3f}, teacher-forced KL {kl:.5f}")
        checks = (
            (
                "Largest BF16 logit gap of a native token",
                "largest_gap",
                largest_gap,
                thresholds["near_tie_logit_tolerance"],
            ),
            (
                "Engine KL to BF16 on a teacher-forced continuation",
                "teacher_forced_kl",
                kl,
                thresholds["teacher_forced_kl_mean"],
            ),
        )
        comparisons = [
            {
                "label": label,
                "name": key,
                "scope": "independent_reference",
                "actual": actual,
                "operator": "<=",
                "expected": bound,
                "passed": actual <= bound,
            }
            for label, key, actual, bound in checks
        ]
    else:
        record_evidence("thresholds", {"token_ids": "exact", "text": "exact"})
        comparisons = [
            {
                "label": label,
                "name": key,
                "scope": "independent_reference",
                "actual": int(actual == expected),
                "operator": "==",
                "expected": 1,
                "passed": actual == expected,
            }
            for label, key, actual, expected in (
                ("Exact generated token IDs", "token_ids", native_ids, reference_ids),
                ("Exact decoded text", "text", native_text, reference_text),
            )
        ]
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": comparisons,
        },
    )
    with evidence_stage("comparison"):
        assert reference_text.strip(), "The reference completion must contain visible text"
        if quantized:
            assert largest_gap <= thresholds["near_tie_logit_tolerance"], {"gaps": gaps}
            assert kl <= thresholds["teacher_forced_kl_mean"], {"teacher_forced_kl_mean": kl}
            assert native_text.strip(), "The quantized completion must contain visible text"
        else:
            assert native_ids == reference_ids
            assert native_text == reference_text
