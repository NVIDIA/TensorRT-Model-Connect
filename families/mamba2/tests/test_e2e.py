# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned whiff Mamba-2 generation through both public native SDKs."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/whiff-mamba2-50m.json").read_text(encoding="utf-8"))
CASES = {item["name"]: item for item in MANIFEST["testcases"]}


def _require_selected(case_name, request):
    cfg = request.config
    testcases = {
        item.strip()
        for raw in cfg.getoption("--e2e-testcase") or ()
        for item in raw.split(",")
        if item.strip()
    }
    models = {
        item.strip()
        for raw in cfg.getoption("--e2e-model") or ()
        for item in raw.split(",")
        if item.strip()
    }
    if path := cfg.getoption("--e2e-models-file"):
        models.update(
            line.strip()
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    aliases = {MANIFEST["family"], MANIFEST["name"]}
    matching_cases = set(CASES) if not models or models & aliases else models & CASES.keys()
    if models and matching_cases and testcases and not matching_cases & testcases:
        pytest.fail(f"Mamba-2 model and testcase filters do not overlap: {models}, {testcases}")
    if case_name not in matching_cases:
        pytest.skip(f"{case_name} was not selected")
    if testcases and case_name not in testcases:
        selected = {
            str(params["case_name"])
            for item in request.session.items
            if (getattr(item, "originalname", "") or "").endswith("e2e")
            and "case_name" in (params := getattr(getattr(item, "callspec", None), "params", {}))
        }
        if not testcases & selected:
            pytest.fail(f"Requested testcase does not match any selected E2E case: {testcases}")
        pytest.skip(f"{case_name} was not selected")
    if not testcases and not models and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("Whiff Mamba-2 E2E requires explicit selection")


def _checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MANIFEST["hf_id"],
            revision=MANIFEST["hf_revision"],
            local_files_only=True,
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
            ],
        )
    )


def _required_path(path):
    assert path.is_file(), f"Required E2E artifact is missing: {path}"
    return str(path)


def _run_json(command):
    with evidence_stage("native"):
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=900, check=False
        )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return json.loads(completed.stdout.strip().split("\n")[-1])


def reference_continuation(checkpoint, prompt_file, count):
    import torch
    from transformers import AutoTokenizer, Mamba2ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    assert MANIFEST["trust_remote_code"] is False
    ids = tokenizer.encode(prompt_file.read_bytes().decode("utf-8"))
    model = Mamba2ForCausalLM.from_pretrained(
        checkpoint,
        dtype=torch.float32,
        local_files_only=True,
        trust_remote_code=MANIFEST["trust_remote_code"],
    ).eval()
    prefix = torch.tensor([ids], dtype=torch.long)
    with torch.inference_mode():
        continuation = model.generate(
            input_ids=prefix,
            attention_mask=torch.ones_like(prefix),
            do_sample=False,
            use_cache=True,
            max_new_tokens=count,
        )[0, len(ids) :].tolist()
    return (
        ids,
        continuation,
        tokenizer.decode(
            continuation, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ),
    )


def verify_tokenizer(executable, checkpoint, prompt, tmp_path):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    tokenizer_path = checkpoint / "tokenizer.json"
    reference = Tokenizer.from_file(str(tokenizer_path))
    public_tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    vocab_size = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))["vocab_size"]
    probes = [prompt, "Café and 中文 🚀", "a</s> \t\u2009b", "<|assistant|>\nHello", "  two spaces"]
    decoding = [[i] for i in range(vocab_size)] + [
        [reference.token_to_id(f"<0x{x:02X}>") for x in (0xF0, 0x9F, 0x9A, 0x80)]
    ]
    file = tmp_path / "tokenizer_probes.json"
    file.write_text(
        json.dumps(
            {
                "vocab_size": vocab_size,
                "encode": probes,
                "decode": decoding,
            }
        ),
        encoding="utf-8",
    )
    native = _run_json([str(executable), str(tokenizer_path), str(file)])
    expected = {
        "encoded": [reference.encode(probe).ids for probe in probes],
        "decoded": [
            [reference.decode(ids, skip_special_tokens=skip) for skip in (False, True)]
            for ids in decoding
        ],
    }
    assert expected["encoded"] == [public_tokenizer.encode(probe) for probe in probes]
    assert expected["decoded"] == [
        [
            public_tokenizer.decode(
                ids, skip_special_tokens=skip, clean_up_tokenization_spaces=False
            )
            for skip in (False, True)
        ]
        for ids in decoding
    ]
    record_comparison(tmp_path, "tokenizer", native, expected, ("encoded", "decoded"))
    invalid = _run_json([str(executable), str(tokenizer_path), str(file), "--invalid-utf8"])
    assert invalid["rejected"] == 2


def record_comparison(directory, name, native, reference, fields):
    import numpy as np

    native_path = directory / f"{name.replace(' ', '-')}-native.npy"
    reference_path = directory / f"{name.replace(' ', '-')}-reference.npy"

    def save(path, result):
        payload = json.dumps({field: result[field] for field in fields}, ensure_ascii=False)
        np.save(path, np.frombuffer(payload.encode("utf-8"), dtype=np.uint8), allow_pickle=False)

    save(native_path, native)
    save(reference_path, reference)
    verdicts = {field: native[field] == reference[field] for field in fields}
    record_evidence(
        "reference_comparison",
        {
            "label": name,
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": field,
                    "label": f"Exact {field}",
                    "scope": "independent_reference",
                    "actual": int(match),
                    "operator": "==",
                    "expected": 1,
                    "passed": match,
                }
                for field, match in verdicts.items()
            ],
        },
    )
    for field, match in verdicts.items():
        assert match, f"{name} differs from reference in {field}"


@pytest.fixture(scope="module")
def runtime_bundle(tmp_path_factory):
    from tensorrt_model_connect import BuildRequest, build
    from tensorrt_model_connect.model_support import load_model_metadata, resolve_family

    with evidence_stage("checkpoint"):
        checkpoint = _checkpoint()
    assert resolve_family(load_model_metadata(checkpoint))[0] == MANIFEST["family"]
    bundle = tmp_path_factory.mktemp("whiff") / MANIFEST["bundle"]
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
    return bundle, checkpoint


@pytest.mark.e2e
@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("case_name", CASES)
def test_e2e(case_name, request, tmp_path):
    _require_selected(case_name, request)
    import struct

    bundle, checkpoint = request.getfixturevalue("runtime_bundle")
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    binaries = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", str(runtime)))
    cpp = _required_path(binaries / "test_mamba2_sdk_cpp")
    c = _required_path(binaries / "test_mamba2_sdk_c")
    tokenizer = _required_path(binaries / "test_mamba2_tokenizer")
    case = CASES[case_name]
    fixture = ROOT / "data" / case["input_fixture"]
    prompt_file = tmp_path / fixture.name
    prompt_file.write_bytes(fixture.read_bytes().removesuffix(b"\n"))
    prompt = prompt_file.read_bytes().decode("utf-8")

    with evidence_stage("reference"):
        prompt_ids, reference_ids, reference_text = reference_continuation(
            checkpoint, prompt_file, case["max_new_tokens"]
        )
    verify_tokenizer(tokenizer, checkpoint, prompt, tmp_path)
    tokens_file = tmp_path / "prefix.bin"
    tokens_file.write_bytes(struct.pack(f"={len(prompt_ids)}i", *prompt_ids))

    record_evidence("checkpoint", {"id": MANIFEST["hf_id"], "revision": MANIFEST["hf_revision"]})
    record_evidence(
        "inputs",
        {
            "prompt": prompt,
            "prompt_file": str(prompt_file),
            "token_ids": prompt_ids,
            "max_new_tokens": case["max_new_tokens"],
        },
    )
    cmd = [str(bundle), str(runtime)]
    limit = f"max_new_tokens={case['max_new_tokens']}"
    native_cpp = _run_json([cpp, *cmd, "text", str(prompt_file), limit])
    native_c = _run_json([c, *cmd, "text", str(prompt_file), limit])
    native_tokens = _run_json([c, *cmd, "tokens", str(tokens_file), limit])
    record_evidence("native", native_cpp)
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    assert reference_ids and reference_text
    for name, native in (
        ("C++ SDK text", native_cpp),
        ("C SDK text", native_c),
        ("C SDK token IDs", native_tokens),
    ):
        record_comparison(
            tmp_path,
            name,
            native,
            {"token_ids": reference_ids, "text": reference_text},
            ("token_ids", "text"),
        )
