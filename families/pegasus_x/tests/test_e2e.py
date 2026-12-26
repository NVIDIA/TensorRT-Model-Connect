# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned PEGASUS-X, native conditional generation, and independent Transformers parity."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).parent
MANIFESTS = {
    path.name: json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))
}
# Case name -> (manifest file name, case).
CASES = {
    case["name"]: (source, case)
    for source, manifest in MANIFESTS.items()
    for case in manifest["testcases"]
}
# Every manifest uses one checkpoint and one source capacity.
_SOURCES = {
    (manifest["hf_id"], manifest["hf_revision"], manifest["max_sequence_length"])
    for manifest in MANIFESTS.values()
}
assert len(_SOURCES) == 1, _SOURCES
((HF_ID, HF_REVISION, MAX_SEQUENCE_LENGTH),) = _SOURCES
NAMES = {manifest["name"] for manifest in MANIFESTS.values()}


def _variant(manifest):
    return manifest["precision"], manifest.get("quantization") or "none"


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    model_filters = set()
    for value in metafunc.config.getoption("--e2e-model"):
        model_filters.update(value.split(","))
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(Path(models_file).read_text().splitlines())
    case_filters = set()
    for value in metafunc.config.getoption("--e2e-testcase"):
        case_filters.update(value.split(","))
    marks = []
    if not (model_filters or case_filters):
        marks = [pytest.mark.skip(reason="select PEGASUS-X E2E explicitly")]
    # Each E2E test covers the cases of the manifests of its variant.
    variant = getattr(getattr(metafunc, "function", None), "trtmc_variant", None)
    matched = []
    for name, (source, _) in CASES.items():
        manifest = MANIFESTS[source]
        if model_filters and not model_filters.intersection({"pegasus_x", manifest["name"], name}):
            continue
        if not case_filters or name in case_filters:
            matched.append((name, _variant(manifest)))
    explicit_family = model_filters.intersection({"pegasus_x", *NAMES, *CASES})
    unknown_local_case = any(
        name.startswith("pegasus-x-large-") and name not in CASES for name in case_filters
    )
    if (explicit_family and not matched) or (not model_filters and unknown_local_case):
        raise pytest.UsageError("No PEGASUS-X case matches the requested filters")
    parameters = [
        pytest.param(name, marks=marks)
        for name, case_variant in matched
        if variant is None or case_variant == variant
    ]
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=HF_ID,
            revision=HF_REVISION,
            local_files_only=True,
        )
    )


def reference_outputs(directory, prompt, limit):
    import torch
    from tokenizers import Tokenizer
    from transformers import PegasusXForConditionalGeneration

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=MAX_SEQUENCE_LENGTH)
    model = (
        PegasusXForConditionalGeneration.from_pretrained(
            directory,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .cuda()
        .eval()
    )
    source = tokenizer.encode(prompt).ids
    assert model.config.block_size // 2 < len(source)
    assert model.config.pad_token_id in source
    reference_input = torch.tensor([source], device="cuda")
    attention_mask = torch.ones_like(reference_input)
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.inference_mode():
            result = model.generate(
                input_ids=reference_input,
                attention_mask=attention_mask,
                do_sample=False,
                num_beams=1,
                max_new_tokens=limit,
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    ids = result[0, 1:].tolist()
    text = tokenizer.decode(ids, skip_special_tokens=True)
    assert ids[-1] == model.config.eos_token_id
    return source, ids, text


def check_tokenizer(directory, prompt, tmp_path):
    from tokenizers import Tokenizer

    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    command = [
        "cmake",
        "--build",
        str(native_build),
        "--target",
        "pegasus_x_tokenizer",
    ]
    subprocess.run(command, check=True, timeout=600)
    path = directory / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))
    prompts = [
        prompt,
        " <mask_1>\tA café and ﬁsh.\r\n",
        "Multiple ▁spaces\u2003and　full width Ａ",
        "世界🙂🪁",
        "ﬁ\u0301 👩\u200d💻",
        "  \u0085🙂\nA",
        "<mask_2>\n🙂  🙂<n>🙂\u200e🪁",
        " \u0085–  <n>a<mask_1><n>\t",
        "plain</s>",
        "",
        "🙂",
    ]
    assert_tokenizer_parity(native_build, path, tokenizer, prompts)

    data = json.loads(path.read_text())
    vocab = data["model"]["vocab"]
    for token, score in (("▁", -1.0), ("text", -1.0), ("▁text", -2.00000001)):
        vocab[tokenizer.token_to_id(token)][1] = score
    near_tie = tmp_path / "near-tie-tokenizer.json"
    near_tie.write_text(json.dumps(data))
    near_tie_tokenizer = Tokenizer.from_file(str(near_tie))
    assert near_tie_tokenizer.encode("text").tokens == ["▁", "text", "</s>"]
    assert_tokenizer_parity(native_build, near_tie, near_tie_tokenizer, ["text"])


def assert_tokenizer_parity(native_build, path, tokenizer, prompts):
    command = [
        str(native_build / "pegasus_x_tokenizer"),
        str(path),
        str(tokenizer.get_vocab_size()),
    ]
    run = subprocess.run(
        command, input=json.dumps(prompts), text=True, capture_output=True, check=True, timeout=120
    )
    expected = []
    for row in tokenizer.encode_batch(prompts):
        expected.append(
            {"ids": row.ids, "text": tokenizer.decode(row.ids, skip_special_tokens=True)}
        )
    assert json.loads(run.stdout) == expected


def record_comparison(directory, label, native, reference):
    native_record = directory / f"{label}-output.json"
    reference_record = directory / "reference-output.json"
    native_record.write_text(json.dumps(native))
    reference_record.write_text(json.dumps(reference))
    checks = []
    for name in ("token_ids", "text"):
        actual = int(native[name] != reference[name])
        checks.append(
            {
                "name": name,
                "label": f"{name} mismatch",
                "scope": "independent_reference",
                "actual": actual,
                "operator": "==",
                "expected": 0,
                "passed": actual == 0,
            }
        )
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "native": native_record,
            "reference": reference_record,
            "checks": checks,
        },
    )


@covers_variant(precision="fp32")
def test_pegasus_x_e2e(case_name, tmp_path):
    check_case(case_name, tmp_path)


@covers_variant(precision="fp16")
def test_pegasus_x_fp16_e2e(case_name, tmp_path):
    check_case(case_name, tmp_path)


def check_case(case_name, tmp_path):
    source_name, case = CASES[case_name]
    manifest = MANIFESTS[source_name]
    assert case["reference_precision"] == "fp32"
    source = ROOT / "data" / case["input"]
    prompt = source.read_text(encoding="utf-8")
    limit = case["max_new_tokens"]
    record_evidence("inputs", {"prompt": prompt, "input_file": source, "max_new_tokens": limit})
    directory = checkpoint()
    record_evidence(
        "checkpoint",
        {"hf_id": HF_ID, "hf_revision": HF_REVISION, "precision": manifest["precision"]},
    )
    assert resolve_family(load_model_metadata(directory))[0] == "pegasus_x"

    with evidence_stage("tokenizer"):
        check_tokenizer(directory, prompt, tmp_path)
    with evidence_stage("device_pipeline"):
        native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
        command = ["cmake", "--build", str(native_build), "--target", "pegasus_x_device_pipeline"]
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=600)
        command = [str(native_build / "pegasus_x_device_pipeline")]
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=90)
    with evidence_stage("reference"):
        source_ids, reference_ids, reference_text = reference_outputs(directory, prompt, limit)
        assert reference_text.strip() and reference_text in prompt
    record_evidence(
        "reference",
        {
            "reference_ids": reference_ids,
            "reference_text": reference_text,
            "source_token_ids": source_ids,
        },
    )

    with evidence_stage("build"):
        bundle = tmp_path / manifest["bundle"]
        build(
            BuildRequest(
                directory,
                bundle,
                manifest["family"],
                manifest["task"],
                manifest["precision"],
                max_sequence_length=MAX_SEQUENCE_LENGTH,
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )

    binary = os.environ["TRTMC_BINARY"]
    runtime = os.environ["TRTMC_RUNTIME_ROOT"]
    command = [
        binary,
        "run",
        str(bundle),
        "--runtime-root",
        runtime,
        "--max-new-tokens",
        str(limit),
    ]
    with evidence_stage("native"):
        text_command = [*command, "--prompt", prompt]
        token_command = [*command, "--token-ids", json.dumps(source_ids)]
        record_evidence("commands", {"argv": text_command})
        result = subprocess.run(
            text_command, capture_output=True, text=True, check=True, timeout=900
        )
        native = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", {"argv": token_command})
        result = subprocess.run(
            token_command, capture_output=True, text=True, check=True, timeout=900
        )
        token_native = json.loads(result.stdout.strip().splitlines()[-1])
        pad_id = load_model_metadata(directory).config["pad_token_id"]
        pad_only_command = [*command[:-1], "1", "--token-ids", json.dumps([pad_id])]
        record_evidence("commands", {"argv": pad_only_command})
        result = subprocess.run(
            pad_only_command, capture_output=True, text=True, check=True, timeout=900
        )
        pad_only_native = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence(
            "pad_only_acceptance",
            {"source_ids": [pad_id], "token_ids": pad_only_native["token_ids"]},
        )
        assert pad_only_native["token_ids"] == [reference_ids[-1]]
    native_ids = native["token_ids"]
    native_text = native["text"]
    record_evidence(
        "native",
        {
            "token_ids": native_ids,
            "text": native_text,
            "token_request": {
                "source_ids": source_ids,
                "token_ids": token_native["token_ids"],
                "text": token_native["text"],
            },
        },
    )
    reference = {"token_ids": reference_ids, "text": reference_text}
    record_comparison(
        tmp_path, "source-text", {"token_ids": native_ids, "text": native_text}, reference
    )
    record_comparison(
        tmp_path,
        "source-token-ids",
        {"token_ids": token_native["token_ids"], "text": token_native["text"]},
        reference,
    )
    with evidence_stage("compare"):
        assert native_ids == reference_ids
        assert native_text == reference_text
        assert token_native["token_ids"] == reference_ids
        assert token_native["text"] == reference_text
