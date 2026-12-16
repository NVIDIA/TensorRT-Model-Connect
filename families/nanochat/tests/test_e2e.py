# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline NanoChat parity through the public build, CLI, and SDK."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from families.nanochat.checkpoint import Config, load_weights, parse_tokenizer, tokenizer_metadata
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

FAMILY = "nanochat"
MANIFEST = json.loads((Path(__file__).parent / "manifests/chinese-nanochat.json").read_bytes())
CASES = {case["name"]: case for case in MANIFEST["testcases"]}
pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _values(raw):
    return {part.strip() for value in raw for part in value.split(",") if part.strip()}


def _selected(request, case_name):
    config = request.config
    models = _values(config.getoption("--e2e-model", default=[]) or [])
    model_file = config.getoption("--e2e-models-file", default=None)
    if model_file:
        models |= _values(
            line
            for line in Path(model_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _values(config.getoption("--e2e-testcase", default=[]) or [])
    if not (models or cases or os.getenv("TRTMC_E2E") == "1"):
        pytest.skip("real NanoChat E2E requires explicit selection")
    matched = {name for name in CASES if not models or {FAMILY, MANIFEST["name"], name} & models}
    if models and matched and cases and not matched & cases:
        pytest.fail(f"no NanoChat case matches {sorted(cases)}")
    if cases and not models:
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if getattr(item, "callspec", None) is not None
            and (item.originalname or "").startswith("test_")
            and (item.originalname or "").endswith("e2e")
        }
        if not cases & collected:
            pytest.fail(f"no collected E2E case matches {sorted(cases)}")
    if case_name not in matched or (cases and case_name not in cases):
        pytest.skip(f"{case_name} was not selected")


@pytest.fixture(scope="session")
def checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="session")
def bundle(tmp_path_factory, checkpoint):
    output = tmp_path_factory.mktemp("nanochat-bundle") / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=output,
            family=FAMILY,
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            max_sequence_length=MANIFEST["max_sequence_length"],
        )
    )
    return output


def _tokenizer_parity(binary, metadata, tokenizer, root):
    metadata_file = root / "tokenizer.json"
    metadata_file.write_text(json.dumps(metadata), encoding="utf-8")
    texts = [
        "",
        "春天来了，公园里的花",
        "小明走进图书馆，拿起一本",
        "A's I'LL aren't 1234567",
        "x'ſ y'Ve z'ſſ",
        "x\v  y\u0085  z",
        "<|bos|>",
        "蛙🐸\n\u00a0",
    ]
    bos_id = tokenizer.encode_single_token("<|bos|>")
    inputs = [*texts, *([token] for token in range(tokenizer.n_vocab))]
    completed = subprocess.run(
        [str(binary), str(metadata_file)],
        input="".join(json.dumps(item) + "\n" for item in inputs),
        text=True,
        capture_output=True,
        timeout=120,
        check=True,
    )
    outputs = completed.stdout.removesuffix("\n").split("\n")
    if len(outputs) != len(inputs):
        pytest.fail(f"Tokenizer probe returned {len(outputs)} records for {len(inputs)} requests")
    for encoded, item in zip(outputs, inputs, strict=True):
        ids = [bos_id, *tokenizer.encode_ordinary(item)] if isinstance(item, str) else item
        text = tokenizer.decode([token_id for token_id in ids if token_id != bos_id])
        if json.loads(encoded) != {"ids": ids, "text": text}:
            pytest.fail(f"NanoChat tokenizer mismatch for {item!r}")


@pytest.fixture(scope="session")
def reference_inputs(checkpoint, tmp_path_factory):
    import tiktoken
    import torch

    configuration = Config.from_json((checkpoint / "config.json").read_bytes())
    state = load_weights(checkpoint / "pytorch_model.bin", configuration)
    assert torch.cuda.is_available(), "selected NanoChat E2E requires CUDA"
    weights = {name: tensor.to("cuda") for name, tensor in state.items()}
    pattern, ranks, special = parse_tokenizer((checkpoint / "tokenizer.pkl").read_bytes())
    tokenizer = tiktoken.Encoding(
        "nanochat-reference", pat_str=pattern, mergeable_ranks=ranks, special_tokens=special
    )
    probe = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_nanochat_tokenizer"
    _tokenizer_parity(
        probe,
        tokenizer_metadata(pattern, ranks, special),
        tokenizer,
        tmp_path_factory.mktemp("nanochat-tokenizer-parity"),
    )
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield configuration, weights, tokenizer
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def _call(argv):
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=600, check=False)
    assert completed.returncode == 0, completed.stderr
    out = json.loads(completed.stdout)
    return {"token_ids": out["token_ids"], "text": out["text"]}


def _compare(tmp_path, case_name, native, cli, reference, context_checks):
    paths = {}
    for label, output in (("native", native), ("reference", reference)):
        path = tmp_path / f"{label}.json"
        path.write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
        paths[label] = path
    checks = {
        "sdk_token_ids": native["token_ids"] == reference["token_ids"],
        "sdk_text": native["text"] == reference["text"],
        "cli_token_ids": cli["token_ids"] == reference["token_ids"],
        "cli_text": cli["text"] == reference["text"],
        "nonempty_continuation": bool(reference["text"].strip()),
        **context_checks,
    }
    record_evidence(
        "reference_comparison",
        {
            "label": case_name,
            "scope": "independent_reference",
            "enforced": True,
            **paths,
            "checks": [
                {
                    "name": name,
                    "label": name.replace("_", " "),
                    "scope": "independent_reference",
                    "actual": int(passed),
                    "operator": "==",
                    "expected": 1,
                    "passed": passed,
                }
                for name, passed in checks.items()
            ],
        },
    )
    with evidence_stage("compare"):
        assert native == reference
        assert cli == reference
        assert reference["text"].strip()
        assert all(context_checks.values()), context_checks


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_e2e(case_name, request, tmp_path):
    _selected(request, case_name)
    from families.nanochat.tests.reference import generate

    case = CASES[case_name]
    context_checks = {}
    source = tmp_path / "prefix.txt"
    prefix = case.get("prompt_prefix", "") * case.get("prompt_prefix_repeats", 0)
    source.write_text(prefix + case["prompt"], encoding="utf-8")
    prompt = source.read_text(encoding="utf-8")
    maximum = case["max_new_tokens"]
    with evidence_stage("build"):
        bundled = request.getfixturevalue("bundle")
    with evidence_stage("native"):
        binary = Path(os.environ["TRTMC_BINARY"])
        runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
        sdk = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_nanochat_sdk_cpp"
        assert binary.is_file() and sdk.is_file()
        argv = [str(sdk), str(bundled), str(runtime), str(source), str(maximum)]
        record_evidence("commands", {"argv": argv})
        record_evidence(
            "inputs", {"source_file": source, "prompt": prompt, "max_new_tokens": maximum}
        )
        native = _call(argv)
        cli = _call(
            [
                str(binary),
                "run",
                str(bundled),
                "--runtime-root",
                str(runtime),
                "--prompt",
                prompt,
                "--max-new-tokens",
                str(maximum),
                "--temperature",
                "0",
            ]
        )
        record_evidence("native", native)
        record_evidence("cli", cli)
    with evidence_stage("reference"):
        configuration, weights, tokenizer = request.getfixturevalue("reference_inputs")
        encoded = [configuration.bos, *tokenizer.encode_ordinary(prompt)]
        if prefix:
            context_checks["exact_context_limit"] = len(encoded) == MANIFEST["max_sequence_length"]
            over_limit = tmp_path / "prefix-over-limit.txt"
            over_limit_prompt = prompt + "\n1"
            over_limit.write_text(over_limit_prompt, encoding="utf-8")
            over_limit_argv = [*argv[:3], str(over_limit), str(maximum)]
            rejected = subprocess.run(
                over_limit_argv,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            over_limit_tokens = 1 + len(tokenizer.encode_ordinary(over_limit_prompt))
            record_evidence(
                "context_limit",
                {
                    "input": over_limit,
                    "argv": over_limit_argv,
                    "token_count": over_limit_tokens,
                    "maximum": MANIFEST["max_sequence_length"],
                    "stderr": rejected.stderr,
                },
            )
            context_checks["reject_over_limit"] = (
                over_limit_tokens > MANIFEST["max_sequence_length"]
                and rejected.returncode != 0
                and "exceeds the token budget" in rejected.stderr
            )
        tokens = generate(encoded, weights, configuration, maximum)
        decoded = tokenizer.decode([token for token in tokens if token != configuration.bos])
        reference = {"token_ids": tokens, "text": decoded}
        record_evidence("reference", reference)
    _compare(tmp_path, case_name, native, cli, reference, context_checks)
