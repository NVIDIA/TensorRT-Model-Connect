# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare FP32 TextContinuation with the Transformers native recurrence."""

import json
import os
from pathlib import Path
import re
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

_MANIFEST = json.loads(
    (Path(__file__).parent / "manifests" / "nx-ai-xlstm-7b.json").read_text(encoding="utf-8")
)
_CASES = {case["name"]: case for case in _MANIFEST["testcases"]}


def _csv(values):
    return {name.strip() for value in values for name in value.split(",") if name.strip()}


def _require_selected(case_name, request):
    models = _csv(request.config.getoption("--e2e-model") or [])
    models_file = request.config.getoption("--e2e-models-file")
    if models_file:
        path = Path(models_file)
        assert path.is_file(), f"E2E models file does not exist: {path}"
        models.update(
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcases = _csv(request.config.getoption("--e2e-testcase") or [])
    if not (models or testcases or os.environ.get("TRTMC_E2E") == "1"):
        pytest.skip("select an xLSTM E2E case or set TRTMC_E2E=1")
    family_aliases = {"xlstm", _MANIFEST["name"]}
    applicable = set(_CASES) if not models or family_aliases & models else set(_CASES) & models
    if models and not applicable:
        pytest.skip("xLSTM was not selected")
    if testcases:
        if models and not applicable & testcases:
            pytest.fail(f"--e2e-testcase {sorted(testcases)} matches no selected xLSTM case")
        if not models:
            collected = {
                item.callspec.params.get("case_name")
                for item in request.session.items
                if re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
                and hasattr(item, "callspec")
            }
            if not testcases & collected:
                pytest.fail(f"--e2e-testcase {sorted(testcases)} matches no collected E2E case")
        applicable &= testcases
    if case_name not in applicable:
        pytest.skip(f"{case_name} was not selected")


@pytest.fixture(scope="session")
def _checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            _MANIFEST["hf_id"],
            revision=_MANIFEST["hf_revision"],
            local_files_only=True,
        )
    )


@pytest.fixture(scope="session")
def _bundle(_checkpoint, tmp_path_factory):
    path = tmp_path_factory.mktemp("xlstm-bundle") / _MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=_checkpoint,
            output_path=path,
            family=_MANIFEST["family"],
            task=_MANIFEST["task"],
            precision=_MANIFEST["precision"],
            max_sequence_length=_MANIFEST["max_sequence_length"],
            tensor_parallel_size=_MANIFEST["tensor_parallel_size"],
        )
    )
    assert path.is_file()
    return path


def _native(bundle, prompt_file, count, *, token_ids=False):
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert binary.is_file() and (runtime / "libtrtmc_model_xlstm.so").is_file()
    command = [
        str(binary),
        "run",
        str(bundle),
        "--runtime-root",
        str(runtime),
        "--token-ids" if token_ids else "--prompt",
        prompt_file.read_text(encoding="utf-8"),
        "--set",
        f"max_new_tokens={count}",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, result.stderr[-6000:]
    return json.loads(result.stdout)


def _reference(checkpoint, prompt_ids, count):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(
        checkpoint,
        local_files_only=True,
        chunkwise_kernel="chunkwise--native_autograd",
        sequence_kernel="native_sequence__native",
        step_kernel="native",
        autocast_kernel_dtype="float32",
        inference_state_dtype="float32",
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            checkpoint,
            config=config,
            dtype=torch.float32,
            local_files_only=True,
        )
        .eval()
        .to("cuda")
    )
    continuation = []
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.inference_mode():
            # The first reference call processes the whole prefix. Later calls
            # exercise the upstream one-token cache contract independently.
            token = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
            cache = None
            for _ in range(count):
                result = model(input_ids=token, cache_params=cache, use_cache=True)
                cache = result.cache_params
                logits = result.logits[0, -1]
                assert logits.shape == (config.vocab_size,) and torch.isfinite(logits).all()
                chosen = logits.argmax().item()
                continuation.append(chosen)
                if chosen == config.eos_token_id:
                    break
                token = torch.tensor([[chosen]], dtype=torch.long, device="cuda")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    return continuation


def _record_comparison(tmp_path, case_name, native, reference, raw):
    artifacts = []
    for label, payload in (("native", native), ("reference", reference)):
        path = tmp_path / f"{label}.json"
        path.write_text(
            json.dumps({"text": payload["text"], "token_ids": payload["token_ids"]}),
            encoding="utf-8",
        )
        artifacts.append(path)
    checks = [
        (
            "tokens",
            "Greedy token IDs match Transformers",
            native["token_ids"] == reference["token_ids"],
        ),
        ("text", "Continuation text matches Transformers", native["text"] == reference["text"]),
        (
            "token_prefix",
            "Explicit prefix IDs match text-prefix continuation",
            (raw["token_ids"], raw["text"]) == (reference["token_ids"], reference["text"]),
        ),
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": case_name,
            "scope": "independent_reference",
            "enforced": True,
            "native": artifacts[0],
            "reference": artifacts[1],
            "checks": [
                {
                    "name": key,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": int(passed),
                    "operator": "==",
                    "expected": 1,
                    "passed": passed,
                }
                for key, label, passed in checks
            ],
        },
    )
    for _, label, passed in checks:
        assert passed, label


@covers_variant(precision="fp32")
@pytest.mark.gpu
@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_e2e(case_name, request, tmp_path):
    _require_selected(case_name, request)
    from transformers import AutoTokenizer

    case = _CASES[case_name]
    checkpoint = request.getfixturevalue("_checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(case["prompt"], encoding="utf-8")
    prompt = prompt_file.read_text(encoding="utf-8")
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if config["force_bos_token_insert"]:
        prompt_ids.insert(0, config["bos_token_id"])
    prefix_file = tmp_path / "prefix.json"
    prefix_file.write_text(json.dumps(prompt_ids), encoding="utf-8")
    count = case["max_new_tokens"]
    record_evidence(
        "inputs",
        {
            "prompt": prompt,
            "source_file": prompt_file,
            "token_ids": prompt_ids,
            "token_prefix_file": prefix_file,
            "max_new_tokens": count,
        },
    )
    record_evidence(
        "checkpoint", {"hf_id": _MANIFEST["hf_id"], "hf_revision": _MANIFEST["hf_revision"]}
    )
    with evidence_stage("build"):
        bundle = request.getfixturevalue("_bundle")
    with evidence_stage("native"):
        native = _native(bundle, prompt_file, count)
        record_evidence("native", native)
        raw = _native(bundle, prefix_file, count, token_ids=True)
    with evidence_stage("reference"):
        ids = _reference(checkpoint, prompt_ids, count)
        reference = {
            "token_ids": ids,
            "text": tokenizer.decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ),
        }
        record_evidence("reference", reference)
    with evidence_stage("compare"):
        _record_comparison(tmp_path, case_name, native, reference, raw)
