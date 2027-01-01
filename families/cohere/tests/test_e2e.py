# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native TextContinuation Task with the pinned FP16 Transformers model.

The FP16 bundle must reproduce the Transformers greedy tokens and text exactly. A
quantized bundle (``quantization`` in its manifest) must give tokens that the
Transformers model, forced through them, ranks within ``near_tie_logit_tolerance``
of its top logit, and the bundle's engine, teacher-forced along a Transformers
greedy continuation, must stay within ``teacher_forced_kl_mean``
(``thresholds/<case>.json``).
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

_FAMILY = "cohere"
_ROOT = Path(__file__).parent
_MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((_ROOT / "manifests").glob("*.json"))
    )
}
_MANIFEST = _MANIFESTS["c4ai-command-r-v01"]
assert all(
    (manifest["hf_id"], manifest["hf_revision"]) == (_MANIFEST["hf_id"], _MANIFEST["hf_revision"])
    for manifest in _MANIFESTS.values()
)
_CASES = {case["name"]: case for manifest in _MANIFESTS.values() for case in manifest["testcases"]}
_CASE_MANIFEST = {
    case["name"]: manifest for manifest in _MANIFESTS.values() for case in manifest["testcases"]
}


def _name_set(values: list[str]) -> set[str]:
    return {name.strip() for value in values for name in value.split(",") if name.strip()}


def _require_selected(case_name: str, request: pytest.FixtureRequest) -> None:
    config = request.config
    models = _name_set(config.getoption("--e2e-model"))
    cases = _name_set(config.getoption("--e2e-testcase"))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        lines = Path(models_file).read_text(encoding="utf-8").splitlines()
        models |= _name_set([line for line in lines if not line.lstrip().startswith("#")])
    if not models and not cases and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("set TRTMC_E2E=1 or select a Cohere testcase")
    manifest = _CASE_MANIFEST.get(case_name, _MANIFEST)
    if models and models.isdisjoint((_FAMILY, manifest["name"])):
        pytest.skip(f"{case_name} was not selected")
    if cases:
        collected = {
            item.callspec.params["case_name"]
            for item in request.session.items
            if hasattr(item, "callspec") and isinstance(item.callspec.params.get("case_name"), str)
        }
        if unknown := cases - collected:
            pytest.fail(f"No collected E2E testcase matches {sorted(unknown)}")
        if models and cases.isdisjoint(_CASES):
            pytest.fail(f"No Cohere testcase matches {sorted(cases)}")
        if case_name not in cases:
            pytest.skip(f"{case_name} was not selected")


@pytest.fixture(scope="module")
def _checkpoint() -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=_MANIFEST["hf_id"], revision=_MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def _bundles(tmp_path_factory: pytest.TempPathFactory, _checkpoint: Path):
    """Build each manifest's bundle once, when its first selected case needs it."""
    built: dict[str, Path] = {}

    def bundle_for(manifest: dict) -> Path:
        if manifest["name"] not in built:
            bundle = tmp_path_factory.mktemp(_FAMILY) / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=_checkpoint,
                    output_path=bundle,
                    family=_FAMILY,
                    task="text_continuation",
                    precision=manifest["precision"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                    max_sequence_length=manifest["max_sequence_length"],
                    quantization=manifest.get("quantization"),
                )
            )
            assert bundle.is_file() and bundle.stat().st_size > 0
            built[manifest["name"]] = bundle
        return built[manifest["name"]]

    return bundle_for


def _run_native(bundle: Path, input_file: Path, max_new_tokens: int) -> dict:
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert binary.is_file() and os.access(binary, os.X_OK)
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / "libtrtmc_model_cohere.so").is_file()
    command = [
        str(binary),
        "run",
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        "--prompt",
        input_file.read_text(encoding="utf-8"),
        "--max-new-tokens",
        str(max_new_tokens),
        "--temperature",
        "0",
    ]
    record_evidence("commands", {"argv": command})
    result = subprocess.run(command, capture_output=True, text=True, timeout=3600)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _run_reference(
    checkpoint: Path, input_file: Path, case: dict, forced: list[int] | None = None
) -> tuple[list[int], str, dict]:
    """Transformers FP16 greedy ids and text; for a quantized case also the reference data.

    With ``forced`` ids the result has their logit gaps (top logit minus the logit of each
    forced token, the model forced through the preceding ones). A case with
    ``teacher_forced_tokens`` also gets the greedy continuation of that length to
    ``teacher_forced_prompt`` and its log-probabilities, for ``_engine_kl``.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "selected Cohere E2E requires CUDA"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    prompt = input_file.read_text(encoding="utf-8")
    # The tokenizer's single-sequence template prepends <BOS_TOKEN>, as the native runtime does.
    tokens = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    assert tokens["input_ids"][0, 0].item() == tokenizer.bos_token_id
    prefix_length = tokens["input_ids"].shape[1]
    assert prefix_length >= case.get("min_prompt_tokens", 1)
    model = (
        AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float16, local_files_only=True)
        .to("cuda:0")
        .eval()
    )

    def forced_logits(prompt_ids: torch.Tensor, ids: list[int]) -> torch.Tensor:
        length = prompt_ids.shape[1]
        sequence = torch.tensor([prompt_ids[0].tolist() + ids], device="cuda:0")
        return model(input_ids=sequence).logits[0, length - 1 : length - 1 + len(ids)].float()

    extra = {}
    try:
        with torch.inference_mode():
            generated = model.generate(
                **tokens,
                do_sample=False,
                max_new_tokens=case["max_new_tokens"],
            )
            ids = generated[0, prefix_length:].tolist()
            if forced:
                logits = forced_logits(tokens["input_ids"], forced)
                chosen = logits.gather(1, torch.tensor(forced, device="cuda:0")[:, None])[:, 0]
                extra["gaps"] = (logits.max(-1).values - chosen).tolist()
            if forced is not None and case.get("teacher_forced_tokens"):
                length = case["teacher_forced_tokens"]
                prompt_ids = tokenizer(case["teacher_forced_prompt"], return_tensors="pt")
                prompt_ids = prompt_ids["input_ids"].to("cuda:0")
                continuation = model.generate(
                    input_ids=prompt_ids,
                    attention_mask=torch.ones_like(prompt_ids),
                    do_sample=False,
                    max_new_tokens=length,
                    min_new_tokens=length,
                )[0, prompt_ids.shape[1] :].tolist()
                extra["teacher_forced"] = {
                    "prompt_ids": prompt_ids[0].tolist(),
                    "tokens": continuation,
                    "log_probs": torch.log_softmax(
                        forced_logits(prompt_ids, continuation), -1
                    ).cpu(),
                }
        return ids, tokenizer.decode(ids, skip_special_tokens=True), extra
    finally:
        model = None
        torch.cuda.empty_cache()


def _read_section(bundle: Path, name: str) -> bytes:
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_kl(bundle: Path, reference: dict) -> float:
    """Mean KL(Transformers FP16 || engine) along the teacher-forced continuation.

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
    capacity, chunk = config["max_cache_length"], config["prefill_chunk_tokens"]
    shape = (1, config["num_key_value_heads"], capacity, config["head_dim"])
    tensors = {}
    for layer in range(config["num_hidden_layers"]):
        for kind in ("k", "v"):
            cache = torch.zeros(shape, dtype=torch.float16, device="cuda")
            tensors[f"cache_{kind}_{layer}"] = tensors[f"present_{kind}_{layer}"] = cache
    logits = torch.empty((1, config["vocab_size"]), dtype=torch.float32, device="cuda")
    key_positions = torch.arange(capacity, dtype=torch.int32, device="cuda")
    length = 0

    def step(ids: list[int]) -> torch.Tensor:
        nonlocal length
        valid = length + len(ids)
        # The native runtime binds the valid rows rounded up to a multiple of 32.
        active = min((valid + 31) // 32 * 32, capacity)
        inputs = {
            "token_id": torch.tensor(ids, dtype=torch.int32, device="cuda"),
            "position_id": torch.arange(length, valid, dtype=torch.int32, device="cuda"),
            "cache_write_indices": torch.tensor([length], dtype=torch.int32, device="cuda"),
            "key_value_lengths": torch.tensor([valid], dtype=torch.int32, device="cuda"),
            "key_positions": key_positions[:active],
        }
        context = contexts[0 if len(ids) > 1 else 1]
        for name, tensor in inputs.items():
            assert context.set_input_shape(name, tuple(tensor.shape))
        for name, tensor in {**inputs, **tensors, "logits": logits}.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        length = valid
        return torch.log_softmax(logits.reshape(-1)[: reference["log_probs"].shape[-1]], -1)

    try:
        prompt, tokens = reference["prompt_ids"], reference["tokens"]
        for start in range(0, len(prompt), chunk):
            log_probs = [step(prompt[start : start + chunk])]
        for token in tokens[:-1]:
            log_probs.append(step([token]))
        actual = torch.stack(log_probs)
        expected = reference["log_probs"].cuda()
        assert torch.isfinite(actual).all()
        return float((expected.exp() * (expected - actual)).sum(-1).mean())
    finally:
        contexts.clear()
        tensors.clear()
        del engine
        torch.cuda.empty_cache()


@pytest.mark.parametrize("case_name", list(_CASES))
def test_cohere_e2e(case_name: str, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    _require_selected(case_name, request)
    case, manifest = _CASES[case_name], _CASE_MANIFEST[case_name]
    quantized = manifest.get("quantization") not in (None, "none")
    input_file = tmp_path / "prompt.txt"
    input_file.write_text(case["prompt"], encoding="utf-8")
    record_evidence(
        "inputs",
        {
            "manifest": manifest,
            "case": case,
            "input_file": input_file,
            "prompt": input_file.read_text(encoding="utf-8"),
        },
    )

    with evidence_stage("build"):
        checkpoint = request.getfixturevalue("_checkpoint")
        bundle = request.getfixturevalue("_bundles")(manifest)
    with evidence_stage("native"):
        native = _run_native(bundle, input_file, case["max_new_tokens"])
        native_ids = native["token_ids"]
        native_text = native["text"]
        record_evidence("native", {"token_ids": native_ids, "text": native_text})
    with evidence_stage("reference"):
        reference_ids, reference_text, extra = _run_reference(
            checkpoint, input_file, case, native_ids if quantized else None
        )
        record_evidence(
            "reference", {"reference_ids": reference_ids, "reference_text": reference_text}
        )
    if not quantized:
        record_evidence("thresholds", {"token_ids": "exact", "text": "exact"})
        with evidence_stage("compare"):
            assert 0 < len(reference_ids) <= case["max_new_tokens"]
            assert native_ids == reference_ids
            assert native_text == reference_text
        return

    thresholds = json.loads((_ROOT / "thresholds" / f"{case_name}.json").read_text("utf-8"))
    thresholds = thresholds["threshold_overrides"]
    record_evidence("thresholds", thresholds)
    with evidence_stage("compare"):
        largest_gap = max(extra["gaps"])
        kl = _engine_kl(bundle, extra["teacher_forced"])
        record_evidence("teacher_forced", {"kl_mean": kl, "gaps": extra["gaps"]})
        print(f"cohere {case_name}: largest gap {largest_gap:.3f}, teacher-forced KL {kl:.5f}")
        assert 0 < len(native_ids) <= case["max_new_tokens"]
        assert native_text.strip(), "The quantized completion must contain visible text"
        assert largest_gap <= thresholds["near_tie_logit_tolerance"], {"gaps": extra["gaps"]}
        assert kl <= thresholds["teacher_forced_kl_mean"], {"teacher_forced_kl_mean": kl}
