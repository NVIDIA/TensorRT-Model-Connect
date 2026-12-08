# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build Trinity-Mini and compare native text continuation with Transformers."""

from __future__ import annotations

import gc
import json
import os
import re
import struct
import subprocess
from functools import cache
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.bundle_writer import BUNDLE_MAGIC
from tools.e2e_evidence import evidence_stage, record_evidence

from families.afmoe.tests.tokenizer_reference import PROMPTS, assert_native_tokenizer

_MANIFEST = json.loads((Path(__file__).parent / "manifests/trinity-mini.json").read_text())
_CASES = {case["name"]: case for case in _MANIFEST["testcases"]}


def _selection(config, key: str) -> set[str]:
    return {
        item.strip()
        for values in config.getoption(key, default=[]) or []
        for item in str(values).split(",")
        if item.strip()
    }


def _require_selected(case_name: str, request) -> None:
    models = _selection(request.config, "--e2e-model")
    models_file = request.config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.update(
            name
            for line in Path(models_file).read_text().splitlines()
            if (name := line.split("#", 1)[0].strip())
        )
    testcases = _selection(request.config, "--e2e-testcase")
    if not models and not testcases and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("select an AFMoE E2E case")
    family_ids = {_MANIFEST["family"], _MANIFEST["name"]}
    model_cases = set(_CASES) if family_ids & models else set(_CASES) & models
    if models and not model_cases:
        pytest.skip("another family was selected")
    if testcases:
        collected = {
            getattr(getattr(item, "callspec", None), "params", {}).get("case_name")
            for item in request.session.items
            if re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
        }
        if (models and not model_cases & testcases) or (not models and not testcases & collected):
            pytest.fail(f"--e2e-testcase {sorted(testcases)} matches no selected case")
        if case_name not in testcases:
            pytest.skip("another case was selected")
    if models and case_name not in model_cases:
        pytest.skip("another case was selected")


@pytest.fixture(scope="session")
def bundles(tmp_path_factory):
    return tmp_path_factory.mktemp("afmoe-bundles")


def _checkpoint() -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            _MANIFEST["hf_id"], revision=_MANIFEST["hf_revision"], local_files_only=True
        )
    )


def _bundle(path: Path, checkpoint: Path) -> Path:
    output = path / _MANIFEST["bundle"]
    if not output.is_file():
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=output,
                family=_MANIFEST["family"],
                task=_MANIFEST["task"],
                precision=_MANIFEST["precision"],
                max_sequence_length=_MANIFEST["max_sequence_length"],
                tensor_parallel_size=_MANIFEST["tensor_parallel_size"],
            )
        )
    assert output.is_file() and output.stat().st_size > 0
    return output


def _verify_bundle_license(bundle: Path, checkpoint: Path) -> None:
    source = (checkpoint / "LICENSE").read_bytes()
    with bundle.open("rb") as stream:
        assert stream.read(len(BUNDLE_MAGIC)) == BUNDLE_MAGIC
        (header_length,) = struct.unpack("<Q", stream.read(8))
        assert 0 < header_length <= 100 << 20
        header = json.loads(stream.read(header_length))
        data_start = stream.tell()
        section = header["sections"]["checkpoint-LICENSE.txt"]
        assert section["length"] == len(source)
        stream.seek(data_start + section["offset"])
        assert stream.read(len(source)) == source


def _reference(checkpoint: Path, prompt: str, max_tokens: int) -> tuple[list[int], str, list[int]]:
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM, GenerationConfig

    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    prompt_ids = tokenizer.encode(prompt).ids
    config = json.loads((checkpoint / "tokenizer_config.json").read_text())
    eos = tokenizer.token_to_id(config["eos_token"])
    pad = tokenizer.token_to_id(config["pad_token"])
    assert eos is not None and pad is not None
    generation = json.loads((checkpoint / "generation_config.json").read_text(encoding="utf-8"))
    stop_ids = generation.get("eos_token_id", eos)
    record_evidence("stop_token_ids", stop_ids if isinstance(stop_ids, list) else [stop_ids])
    model = (
        AutoModelForCausalLM.from_pretrained(
            checkpoint,
            local_files_only=True,
            trust_remote_code=False,
            dtype={"bf16": torch.bfloat16}[_MANIFEST["reference_precision"]],
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    try:
        ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
        with torch.inference_mode():
            result = model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                generation_config=GenerationConfig(
                    do_sample=False,
                    max_new_tokens=max_tokens,
                    eos_token_id=stop_ids,
                    pad_token_id=pad,
                    suppress_tokens=list(
                        range(tokenizer.get_vocab_size(), model.config.vocab_size)
                    ),
                ),
            )
        output_ids = result[0, len(prompt_ids) :].tolist()
        return output_ids, tokenizer.decode(output_ids), prompt_ids
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def _exact_check(name: str, label: str, passed: bool) -> dict:
    return {
        "name": name,
        "label": label,
        "scope": "independent_reference",
        "actual": int(passed),
        "operator": "==",
        "expected": 1,
        "passed": passed,
    }


def _answer(text: str) -> str:
    return text.strip().removesuffix(".").casefold()


def _record_comparison(
    tmp_path: Path,
    native_ids,
    native_text,
    reference_ids,
    reference_text,
    expected_answer,
) -> None:
    native_file = tmp_path / "native.txt"
    reference_file = tmp_path / "reference.txt"
    native_file.write_text(native_text, encoding="utf-8")
    reference_file.write_text(reference_text, encoding="utf-8")
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_file,
            "reference": reference_file,
            "checks": [
                _exact_check("token_ids", "Generated token IDs", native_ids == reference_ids),
                _exact_check("decoded_text", "Decoded text", native_text == reference_text),
                _exact_check(
                    "answer",
                    "Expected answer",
                    _answer(native_text) == _answer(reference_text) == _answer(expected_answer),
                ),
            ],
        },
    )


@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_afmoe_e2e(case_name, request, bundles, tmp_path):
    _require_selected(case_name, request)
    case = _CASES[case_name]
    binary = Path(os.environ["TRTMC_BINARY"]).resolve()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    assert binary.is_file()
    assert (runtime / "libtrtmc_model_afmoe.so").is_file()
    checkpoint = _checkpoint()
    _verify_tokenizer(checkpoint, Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]).resolve())
    prompt = case["prompt"]
    max_tokens = case["max_new_tokens"]
    record_evidence("inputs", {"prompt": prompt, "max_new_tokens": max_tokens})
    record_evidence(
        "checkpoint", {"hf_id": _MANIFEST["hf_id"], "hf_revision": _MANIFEST["hf_revision"]}
    )

    with evidence_stage("build"):
        bundle = _bundle(bundles, checkpoint)
        _verify_bundle_license(bundle, checkpoint)
    with evidence_stage("native"):
        native = subprocess.run(
            [
                binary,
                "run",
                bundle,
                "--runtime-root",
                runtime,
                "--prompt",
                prompt,
                "--temperature",
                "0",
                "--max-new-tokens",
                str(max_tokens),
            ],
            encoding="utf-8",
            capture_output=True,
            check=False,
            timeout=1800,
        )
        assert native.returncode == 0, native.stderr[-4000:]
        output = json.loads(native.stdout)
        native_ids, native_text = output["token_ids"], output["text"]
        record_evidence("native", {"token_ids": native_ids, "text": native_text})
    with evidence_stage("reference"):
        reference_ids, reference_text, prompt_ids = _reference(checkpoint, prompt, max_tokens)
        record_evidence(
            "reference", {"reference_ids": reference_ids, "reference_text": reference_text}
        )
    with evidence_stage("compare"):
        expected_answer = case["expected_answer"]
        _record_comparison(
            tmp_path, native_ids, native_text, reference_ids, reference_text, expected_answer
        )
        assert native_ids and len(native_ids) <= max_tokens
        assert len(prompt_ids) >= case.get("min_prompt_tokens", 1)
        assert native_ids == reference_ids
        assert native_text == reference_text
        assert _answer(native_text) == _answer(reference_text) == _answer(expected_answer)


def verify_pinned_tokenizer(probe: Path, checkpoint: Path) -> None:
    prompts = PROMPTS + [case["prompt"] for case in _CASES.values()]
    assert_native_tokenizer(probe, checkpoint / "tokenizer.json", prompts)


@cache
def _verify_tokenizer(checkpoint: Path, build_dir: Path) -> None:
    probe = build_dir / "test_afmoe_tokenizer"
    subprocess.run(
        ["cmake", "--build", build_dir, "--target", "test_afmoe_tokenizer"],
        check=True,
        timeout=300,
    )
    verify_pinned_tokenizer(probe, checkpoint)
