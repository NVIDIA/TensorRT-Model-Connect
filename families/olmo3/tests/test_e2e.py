# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline parity through the public TextContinuation CLI.

The BF16 bundle must reproduce the Transformers BF16 greedy tokens exactly. The
FP8 bundle (``quantization`` in its manifest) must give the expected answer;
Transformers BF16, forced through the native tokens, must rank each of them
within ``near_tie_logit_tolerance`` of its top logit; and the bundle's engine,
teacher-forced along a Transformers greedy continuation, must stay within
``teacher_forced_kl_mean`` (``thresholds/<case>.json``).
"""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence


_FAMILY = "olmo3"
_TEST_DIR = Path(__file__).resolve().parent
_MANIFESTS = [json.loads(path.read_text()) for path in sorted((_TEST_DIR / "manifests").glob("*.json"))]
_CASES = {case["name"]: (manifest, case) for manifest in _MANIFESTS for case in manifest["testcases"]}


def _csv_values(values: list[str]) -> set[str]:
    return {item.strip() for value in values for item in str(value).split(",") if item.strip()}


def _selection(config) -> tuple[set[str], set[str]]:
    """Names selected by --e2e-model or --e2e-models-file, and testcases selected by --e2e-testcase."""
    models = _csv_values(config.getoption("--e2e-model", default=[]) or [])
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        path = Path(models_file)
        assert path.is_file(), f"E2E models file does not exist: {path}"
        models |= {
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    testcases = _csv_values(config.getoption("--e2e-testcase", default=[]) or [])
    return models, testcases


def _collected_cases(items) -> set[str]:
    """The E2E cases of every family collected in this session: the ``case_name`` parameter of each ``test_*e2e``
    item, which the shared evidence recorder and CI's JUnit check also read."""
    cases = set()
    for item in items:
        parameters = getattr(getattr(item, "callspec", None), "params", {})
        if re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "") and "case_name" in parameters:
            cases.add(str(parameters["case_name"]))
    return cases


def _require_selected(case_name: str, manifest: dict, config, collected: set[str]) -> None:
    models, testcases = _selection(config)
    if os.environ.get("TRTMC_E2E") != "1" and not (models or testcases):
        pytest.skip("real family E2E requires TRTMC_E2E=1 or an explicit E2E selection")
    if models and not ({_FAMILY, manifest["name"], case_name} & models):
        pytest.skip(f"{case_name} was not selected")
    if testcases and case_name not in testcases:
        # Testcases narrow the selection. When they share no case with what --e2e-model selects in this family, or,
        # without --e2e-model, with the E2E cases collected in this session, the selection is wrong, and it must not
        # pass by running none. A testcase of another family collected in this session skips here.
        selected = {name for name, (other, _) in _CASES.items() if {_FAMILY, other["name"], name} & models}
        if models and not selected & testcases:
            pytest.fail(
                f"--e2e-testcase {sorted(testcases)} matches none of the selected {_FAMILY} cases: {sorted(selected)}"
            )
        if not models and not testcases & collected:
            pytest.fail(f"--e2e-testcase {sorted(testcases)} matches no E2E case collected in this session")
        pytest.skip(f"{case_name} was not selected")


def _checkpoint(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    )


@pytest.fixture(scope="module")
def _bundles(tmp_path_factory):
    """Build each manifest's bundle once, on first use."""
    from tensorrt_model_connect.build import BuildRequest, build

    built = {}

    def bundle(manifest: dict) -> tuple[Path, Path]:
        if manifest["name"] not in built:
            assert manifest["tensor_parallel_size"] == 1
            model_dir = _checkpoint(manifest)
            path = tmp_path_factory.mktemp(manifest["name"]) / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=model_dir,
                    output_path=path,
                    family=_FAMILY,
                    task=manifest["task"],
                    precision=manifest["precision"],
                    quantization=manifest.get("quantization"),
                    max_sequence_length=manifest["max_sequence_length"],
                )
            )
            assert path.is_file() and path.stat().st_size > 0
            built[manifest["name"]] = path, model_dir
        return built[manifest["name"]]

    return bundle


def _native(bundle: Path, case: dict, prompt: str) -> dict:
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert binary.is_file() and os.access(binary, os.X_OK)
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / "libtrtmc_model_olmo3.so").is_file()
    command = [
        str(binary), "run", str(bundle), "--runtime-root", str(runtime_root),
        "--prompt", prompt, "--max-new-tokens", str(case["max_new_tokens"]),
        "--temperature", "0", "--use-chat-template", str(case["use_chat_template"]).lower(),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def _reference(model_dir: Path, case: dict, prompt: str, forced: list[int] | None = None) -> dict:
    """Transformers BF16 greedy text and ids, and for FP8 cases the reference data.

    With ``forced`` ids the result has their logit gaps (top logit minus the
    logit of each forced token, the model forced through the preceding ones).
    A case with ``teacher_forced_tokens`` also gets the greedy answer of that
    length to ``teacher_forced_prompt`` (in the chat template) and its
    log-probabilities, for ``_engine_kl``.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "Selected Olmo 3 E2E requires CUDA"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    rendered = (
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        if case["use_chat_template"]
        else prompt
    )
    inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().to("cuda")

    def generate(prompt_ids, tokens: int, **options) -> list[int]:
        output = model.generate(
            input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids), do_sample=False, use_cache=True,
            temperature=None, top_p=None, max_new_tokens=tokens, **options,
        )
        return output[0, prompt_ids.shape[1]:].tolist()

    def forced_logits(prompt_ids, tokens: list[int]):
        length = prompt_ids.shape[1]
        sequence = torch.tensor([prompt_ids[0].tolist() + tokens], device="cuda")
        return model(input_ids=sequence).logits[0, length - 1 : length - 1 + len(tokens)].float()

    try:
        with torch.inference_mode():
            ids = generate(inputs.input_ids, case["max_new_tokens"])
            result = {"text": tokenizer.decode(ids, skip_special_tokens=True), "ids": ids, "rendered": rendered}
            if forced:
                logits = forced_logits(inputs.input_ids, forced)
                chosen = logits.gather(1, torch.tensor(forced, device="cuda")[:, None])[:, 0]
                result["gaps"] = (logits.max(-1).values - chosen).tolist()
            if case.get("teacher_forced_tokens"):
                count = case["teacher_forced_tokens"]
                prompt_ids = tokenizer(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": case["teacher_forced_prompt"]}],
                        tokenize=False, add_generation_prompt=True,
                    ),
                    add_special_tokens=False, return_tensors="pt",
                ).input_ids.to("cuda")
                tokens = generate(prompt_ids, count, min_new_tokens=count)
                result["teacher_forced"] = {
                    "prompt_ids": prompt_ids[0].tolist(),
                    "tokens": tokens,
                    "log_probs": torch.log_softmax(forced_logits(prompt_ids, tokens), -1).cpu(),
                }
    finally:
        model = None
        torch.cuda.empty_cache()
    return result


def _read_section(bundle: Path, name: str) -> bytes:
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_kl(bundle: Path, reference: dict) -> float:
    """Mean KL(Transformers BF16 || engine) along the teacher-forced continuation.

    The bundle's engine runs like the native runtime: profile 0 prefills the
    prompt in chunks, profile 1 decodes one row; the new K/V rows are copied
    behind the cache.
    """
    import tensorrt as trt
    import torch

    config = json.loads(_read_section(bundle, "runtime.json"))
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle, "engine.plan")
    )
    stream = torch.cuda.Stream()
    contexts = []
    for profile in (0, 1):
        context = engine.create_execution_context()
        context.set_optimization_profile_async(profile, stream.cuda_stream)
        contexts.append(context)
    capacity, width = config["max_cache_length"], config["kv_width"]
    layers, chunk = config["num_hidden_layers"], config["prefill_chunk_rows"]
    caches = {
        f"cache_{kind}_{layer}": torch.zeros(capacity, width, dtype=torch.bfloat16, device="cuda")
        for layer in range(layers)
        for kind in ("k", "v")
    }
    position = 0

    def step(ids: list[int]):
        nonlocal position
        rows = len(ids)
        context = contexts[0 if rows > 1 else 1]
        mask = torch.full((rows, capacity + rows), -1e4, device="cuda")
        mask[:, :position] = 0
        mask[:, capacity:] = torch.triu(torch.full((rows, rows), -1e4, device="cuda"), 1)
        tensors = {
            "token_id": torch.tensor(ids, dtype=torch.int32, device="cuda"),
            "position_id": torch.arange(position, position + rows, dtype=torch.int32, device="cuda"),
            "attention_mask": mask,
            **caches,
        }
        for name, tensor in tensors.items():
            context.set_input_shape(name, tuple(tensor.shape))
            context.set_tensor_address(name, tensor.data_ptr())
        outputs = {}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                dtype = torch.float32 if name == "logits" else torch.bfloat16
                outputs[name] = torch.empty(tuple(context.get_tensor_shape(name)), dtype=dtype, device="cuda")
                context.set_tensor_address(name, outputs[name].data_ptr())
        stream.wait_stream(torch.cuda.current_stream())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        for layer in range(layers):
            for kind in ("k", "v"):
                caches[f"cache_{kind}_{layer}"][position : position + rows] = outputs[f"present_{kind}_{layer}"]
        position += rows
        return torch.log_softmax(outputs["logits"].reshape(-1), -1)

    prompt, tokens = reference["prompt_ids"], reference["tokens"]
    for start in range(0, len(prompt), chunk):
        log_probs = [step(prompt[start : start + chunk])]
    for token in tokens[:-1]:
        log_probs.append(step([token]))
    actual = torch.stack(log_probs)
    expected = reference["log_probs"].cuda()
    assert torch.isfinite(actual).all()
    return float((expected.exp() * (expected - actual)).sum(-1).mean())


def _record_comparison(tmp_path, native, reference, checks):
    scope = "independent_reference"
    native_path = tmp_path / "native.json"
    reference_path = tmp_path / "transformers.json"
    native_path.write_text(json.dumps(native), encoding="utf-8")
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    record_evidence(
        "reference_comparison",
        {
            "label": "Olmo 3 greedy continuation",
            "scope": scope,
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name, "label": label, "scope": check_scope, "actual": actual,
                    "operator": operator, "expected": expected,
                    "passed": actual == expected if operator == "==" else actual <= expected,
                }
                for name, label, check_scope, actual, operator, expected in checks
            ],
        },
    )


@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_e2e(case_name: str, request, tmp_path: Path) -> None:
    manifest, case = _CASES[case_name]
    quantized = manifest.get("quantization") not in (None, "none")
    _require_selected(case_name, manifest, request.config, _collected_cases(request.session.items))
    path = _TEST_DIR / "data" / case["prompt_file"]
    prompt = path.read_bytes().decode("utf-8").removesuffix("\n")
    fed_file = tmp_path / path.name
    fed_file.write_bytes(prompt.encode("utf-8"))
    prompt = fed_file.read_bytes().decode("utf-8")
    record_evidence("inputs", {"prompt": prompt, "prompt_file": fed_file, "max_new_tokens": case["max_new_tokens"]})
    with evidence_stage("build"):
        bundle, model_dir = request.getfixturevalue("_bundles")(manifest)
    with evidence_stage("native"):
        native = _native(bundle, case, prompt)
    native_ids, native_text = native["token_ids"], native["text"]
    with evidence_stage("reference"):
        reference = _reference(model_dir, case, prompt, forced=native_ids if quantized else None)
    reference_text, reference_ids = reference["text"], reference["ids"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    record_evidence("diagnostics", {"rendered_prompt": reference["rendered"]})
    answer = int(native_text.strip().casefold() == case["expected"].casefold())
    scope = "independent_reference"
    if quantized:
        thresholds = json.loads((_TEST_DIR / "thresholds" / f"{case_name}.json").read_text())["threshold_overrides"]
        gaps = reference["gaps"]
        largest_gap = max(gaps) if gaps else float("inf")
        with evidence_stage("compare"):
            kl = _engine_kl(bundle, reference["teacher_forced"])
        record_evidence("teacher_forced", {"kl_mean": kl, "gaps": gaps})
        checks = (
            ("expected_answer", "Continuation answers the prompt", "contract", answer, "==", 1),
            ("largest_gap", "Largest BF16 logit gap of a native token", scope, largest_gap, "<=",
             thresholds["near_tie_logit_tolerance"]),
            ("teacher_forced_kl", "Engine KL to BF16 on a teacher-forced continuation", scope, kl, "<=",
             thresholds["teacher_forced_kl_mean"]),
        )
    else:
        checks = (
            ("token_ids", "Greedy token IDs equal Transformers", scope, int(native_ids == reference_ids), "==", 1),
            ("decoded_text", "Decoded text equals Transformers", scope, int(native_text == reference_text), "==", 1),
            ("expected_answer", "Continuation answers the prompt", "contract", answer, "==", 1),
        )
    _record_comparison(
        tmp_path, {"text": native_text, "token_ids": native_ids},
        {"text": reference_text, "token_ids": reference_ids}, checks,
    )
    if quantized:
        assert gaps and largest_gap <= thresholds["near_tie_logit_tolerance"], {"gaps": gaps}
        assert kl <= thresholds["teacher_forced_kl_mean"], {"teacher_forced_kl_mean": kl}
    else:
        assert native_ids == reference_ids
        assert native_text == reference_text
    assert answer, {"native": native_text, "expected": case["expected"]}
