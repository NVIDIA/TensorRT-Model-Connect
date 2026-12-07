# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline ZAYA1-8B parity through the public text-continuation Task."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

from ..config import parse_config, read_object
from ..tokenizer_contract import load_tokenizer


ROOT = Path(__file__).resolve().parent
FAMILY = "zaya"
MANIFEST = read_object(ROOT / "manifests" / "zaya1-8b-bf16.json")
CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def _names(config, option):
    return {
        name.strip()
        for value in config.getoption(option, default=[]) or []
        for name in value.split(",")
        if name.strip()
    }


def _require_selected(request, case_name):
    models = _names(request.config, "--e2e-model")
    models_file = request.config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    requested = _names(request.config, "--e2e-testcase")
    if not (models or requested or os.environ.get("TRTMC_E2E") == "1"):
        pytest.skip("select this checkpoint to run its full E2E")
    if models and not models.intersection({FAMILY, MANIFEST["name"], case_name}):
        pytest.skip("different model selected")
    if requested and case_name not in requested:
        if models:
            pytest.fail("testcase selection does not match the selected Zaya model")
        collected = {
            str(item.callspec.params["case_name"])
            for item in request.session.items
            if getattr(item, "originalname", "").endswith("e2e")
            and hasattr(item, "callspec")
            and "case_name" in item.callspec.params
        }
        if not requested.intersection(collected):
            pytest.fail("testcase selection did not match any collected E2E")
        pytest.skip("different testcase selected")


def _run_json(args, *, input_text=None, timeout=300):
    result = subprocess.run(args, input=input_text, capture_output=True, text=True, timeout=timeout)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _tokenizer_parity(checkpoint, tokenizer, prompt, build_dir, tmp_path):
    from shutil import which

    assert which("cmake"), "tokenizer probe requires cmake"
    subprocess.run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--parallel",
            "4",
            "--target",
            "zaya_tokenizer_probe",
        ],
        check=True,
        timeout=180,
    )
    cfg = parse_config(read_object(checkpoint / "config.json"))
    path = tmp_path / "tokenizer-tables.json"
    path.write_bytes(load_tokenizer(checkpoint / "tokenizer.json", cfg))
    probe = build_dir / "families" / FAMILY / "zaya_tokenizer_probe"
    probes = [
        prompt,
        "Hello world",
        "  leading  and   multiple   spaces  ",
        "def add(a, b):\n    return a + b\n",
        "中文测试 🙂 \t\t\t\n\n\n 𐐀",
        "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n",
        "a<think>step 1</think> b",
        "<unused0>foo<mask>bar[multimodal]baz",
        "<start_of_image><image_soft_token><end_of_image>",
        "<bos>Hello",
        "   ",
        "a\u2581b",
    ]
    raw_tokenizer_meta = read_object(checkpoint / "tokenizer.json")
    has_trailing_eos = len(raw_tokenizer_meta["post_processor"]["single"]) == 3
    rows = _run_json(
        [str(probe), str(path), str(cfg.vocab_size), str(cfg.bos_token_id)],
        input_text=json.dumps(probes),
    )
    for message, row in zip(probes, rows, strict=True):
        expected_raw = tokenizer.encode(message, add_special_tokens=False).ids
        expected_with_special = tokenizer.encode(message, add_special_tokens=True).ids
        assert expected_with_special[0] == cfg.bos_token_id
        if has_trailing_eos:
            assert expected_with_special[-1] == cfg.eos_token_id
            expected_with_bos = expected_with_special[:-1]
        else:
            expected_with_bos = expected_with_special
        assert expected_with_bos == [cfg.bos_token_id, *expected_raw]
        assert row["raw_ids"] == expected_raw
        assert row["ids"] == expected_with_bos
        assert row["decoded"] == tokenizer.decode(expected_with_bos, skip_special_tokens=True)

    # Verify native single-token decode across the entire sampler-emittable vocabulary.
    all_decoded = _run_json(
        [str(probe), str(path), str(cfg.vocab_size), str(cfg.bos_token_id), "--decode-all"]
    )
    vocab_count = tokenizer.get_vocab_size()
    expected_all = tokenizer.decode_batch(
        [[token_id] for token_id in range(vocab_count)], skip_special_tokens=True
    )
    assert all_decoded == expected_all

    long_piece = subprocess.run(
        [str(probe), str(path), str(cfg.vocab_size), str(cfg.bos_token_id), "2"],
        input=json.dumps(["a" * 700]),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert long_piece.returncode != 0
    assert "budget" in long_piece.stderr

    for index, invalid in enumerate((b"\xf0\x9f", b"\xed\xa0\x80")):
        invalid_file = tmp_path / f"invalid-utf8-{index}"
        invalid_file.write_bytes(invalid)
        malformed = subprocess.run(
            [
                str(probe),
                str(path),
                str(cfg.vocab_size),
                str(cfg.bos_token_id),
                "8192",
                str(invalid_file),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert malformed.returncode != 0
        assert "not valid UTF-8" in malformed.stderr


@pytest.mark.parametrize("case_name", CASES)
def test_e2e(case_name, request, tmp_path):
    _require_selected(request, case_name)
    import torch
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    from .reference import ZayaReference

    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    checkpoint = Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"],
            revision=MANIFEST["hf_revision"],
            local_files_only=True,
        )
    )
    assert torch.cuda.is_available(), "this testcase requires a CUDA GPU"
    case = CASES[case_name]
    input_file = ROOT / "data" / case["prompt_file"]
    prompt = read_object(input_file)["prompt"]
    record_evidence("inputs", {"prompt": prompt, "filename": input_file.name})
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    _tokenizer_parity(checkpoint, tokenizer, prompt, build_dir, tmp_path)

    cfg = parse_config(read_object(checkpoint / "config.json"))
    limit = case["max_new_tokens"]
    prompt_ids = [cfg.bos_token_id, *tokenizer.encode(prompt, add_special_tokens=False).ids]
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        reference_ids = ZayaReference(checkpoint, "cuda").generate(
            prompt_ids, limit, tokenizer.get_vocab_size()
        )
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.cuda.empty_cache()
    reference_text = tokenizer.decode(reference_ids, skip_special_tokens=True)

    bundle = tmp_path / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=bundle,
            family=FAMILY,
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            max_sequence_length=MANIFEST["max_sequence_length"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        )
    )
    reply = _run_json(
        [
            str(binary),
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            prompt,
            "--max-new-tokens",
            str(limit),
            "--temperature",
            "0",
        ],
        timeout=900,
    )
    native_ids, native_text = reply["token_ids"], reply["text"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    native_path = tmp_path / "native-ids.npy"
    reference_path = tmp_path / "reference-ids.npy"
    np.save(native_path, np.asarray(native_ids, dtype=np.int64), allow_pickle=False)
    np.save(reference_path, np.asarray(reference_ids, dtype=np.int64), allow_pickle=False)
    checks = [
        {
            "name": "decode_length_min",
            "label": "Reference decode length >= 2",
            "scope": "contract",
            "actual": len(reference_ids),
            "expected": 2,
            "operator": ">=",
            "passed": len(reference_ids) >= 2,
        },
        {
            "name": "decode_length_max",
            "label": "Reference decode length <= limit",
            "scope": "contract",
            "actual": len(reference_ids),
            "expected": limit,
            "operator": "<=",
            "passed": len(reference_ids) <= limit,
        },
        {
            "name": "reference_answer",
            "label": "Reference answers Paris.",
            "scope": "contract",
            "actual": int(reference_text.strip() == "Paris."),
            "expected": 1,
            "operator": "==",
            "passed": reference_text.strip() == "Paris.",
        },
        {
            "name": "native_answer",
            "label": "Native answers Paris.",
            "scope": "contract",
            "actual": int(native_text.strip() == "Paris."),
            "expected": 1,
            "operator": "==",
            "passed": native_text.strip() == "Paris.",
        },
    ]
    for name, label, passed in (
        ("token_ids", "Exact generated token IDs", native_ids == reference_ids),
        ("decoded_text", "Exact decoded text", native_text == reference_text),
    ):
        checks.append(
            {
                "name": name,
                "label": label,
                "scope": "independent_reference",
                "actual": int(passed),
                "expected": 1,
                "operator": "==",
                "passed": passed,
            }
        )
    record_evidence(
        "reference_comparison",
        {
            "label": "ZAYA1-8B continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": checks,
        },
    )
    assert 2 <= len(reference_ids) <= limit, "the reference must exercise decode beyond the prefix"
    assert reference_text.strip() == "Paris."
    assert native_text.strip() == "Paris."
    assert native_ids == reference_ids
    assert native_text == reference_text
