# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the native CLI and SDKs against the independent Transformers reference."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

from families.blenderbot_small.config import Config
from families.blenderbot_small.tokenizer import tokenizer_config


ROOT = Path(__file__).parent
FAMILY = "blenderbot_small"
MANIFEST = json.loads((ROOT / "manifests/blenderbot-small-90m.json").read_text(encoding="utf-8"))
CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def _selected(config, option):
    return {
        s.strip() for group in config.getoption(option) or () for s in group.split(",") if s.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _selected(config, "--e2e-model")
    model_file = config.getoption("--e2e-models-file")
    if model_file:
        models.update(
            name
            for line in Path(model_file).read_text(encoding="utf-8").splitlines()
            if (name := line.strip()) and not name.startswith("#")
        )
    cases = _selected(config, "--e2e-testcase")
    selected = [
        name
        for name in CASES
        if (not models or models & {name, FAMILY, MANIFEST["name"]})
        and (not cases or name in cases)
    ]
    if models & {FAMILY, MANIFEST["name"], *CASES} and not selected:
        raise pytest.UsageError("No BlenderBot Small E2E cases match the requested selectors")
    if not models and not cases:
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="explicit E2E selector required"))
            for name in CASES
        ]
    metafunc.parametrize("case_name", selected)


def _required_path(name: str) -> Path:
    value = os.environ.get(name)
    assert value, f"selected BlenderBot Small E2E requires {name}"
    path = Path(value).resolve()
    assert path.exists(), f"selected BlenderBot Small E2E requires an existing {name}: {path}"
    return path


def _run_json(args, runtime: Path, stdin: str | None = None):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, (str(runtime), env.get("LD_LIBRARY_PATH", "")))
    )
    result = subprocess.run(
        [str(arg) for arg in args],
        input=stdin,
        text=True,
        capture_output=True,
        timeout=300,
        env=env,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    payloads = [line for line in result.stdout.splitlines() if line.startswith(("{", "["))]
    assert len(payloads) == 1, result.stdout[-4000:]
    return json.loads(payloads[0])


def _model_dir() -> Path:
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"],
            revision=MANIFEST["hf_revision"],
            local_files_only=True,
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "pytorch_model.bin",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "vocab.json",
                "merges.txt",
            ],
        )
    )
    assert path.name == MANIFEST["hf_revision"]
    return path


def _compare_tokenizer(directory, tokenizer, executable, runtime, temp_dir):
    config = Config.from_directory(directory, MANIFEST["max_sequence_length"])
    data = temp_dir / "tokenizer.json"
    data.write_text(json.dumps(tokenizer_config(directory, config)), encoding="utf-8")
    prompts = [
        *((ROOT / case["input_file"]).read_text(encoding="utf-8") for case in CASES.values()),
        "Café, ＡＢＣ, İSTANBUL! Greek ΟΣ and emoji 🚀.",
        "Don't (panic)!\nNext line, a\u00a0b.\n\nLast line.",
        "A__start__B __unk__ __end__",
        " hello ; x-y. Let's go.",
        "Apostrophe'\nnext; and a double line break.\n\nDone.",
        "supercalifragilisticexpialidocious" * 50,
        "aaaaaaaababababab" * 30,
    ]
    ids = [tokenizer(prompt)["input_ids"] for prompt in prompts]
    vocab = range(config.vocab_size)
    decoded = [
        *ids,
        [0, 1, 2, 3],
        [5, 8, 6],
        *([token] for token in vocab),
        *(list(vocab[start : start + 256]) for start in range(0, config.vocab_size, 256)),
    ]
    actual = _run_json(
        [executable, data],
        runtime,
        json.dumps({"vocab": config.vocab_size, "prompts": prompts, "tokens": decoded}),
    )
    assert actual["ids"] == ids
    assert actual["text"] == [
        tokenizer.decode(sequence, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for sequence in decoded
    ]

    too_long = subprocess.run(
        [str(executable), str(data)],
        input=json.dumps({"vocab": config.vocab_size, "prompts": ["a" * 1_000_000], "tokens": []}),
        text=True,
        capture_output=True,
        timeout=10,
        env={
            **os.environ,
            "LD_LIBRARY_PATH": os.pathsep.join(
                filter(None, [str(runtime), os.environ.get("LD_LIBRARY_PATH")])
            ),
        },
    )
    assert too_long.returncode != 0
    assert "word cannot fit the remaining token capacity" in too_long.stderr


def _compare_output(label, native, reference, tmp_path):
    native_path = tmp_path / f"{label}-native.json"
    reference_path = tmp_path / f"{label}-reference.json"
    native_path.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(json.dumps(reference, ensure_ascii=False), encoding="utf-8")
    checks = []
    for field in ("token_ids", "text"):
        equal = native[field] == reference[field]
        checks.append(
            {
                "name": field,
                "label": f"Exact {field.replace('_', ' ')}",
                "scope": "independent_reference",
                "actual": int(equal),
                "operator": "==",
                "expected": 1,
                "passed": equal,
            }
        )
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": checks,
        },
    )
    assert native["token_ids"] == reference["token_ids"], label
    assert native["text"] == reference["text"], label


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    directory = _model_dir()
    runtime = _required_path("TRTMC_RUNTIME_ROOT")
    binary = _required_path("TRTMC_BINARY")
    native_dir = _required_path("TRTMC_NATIVE_BUILD_DIR")
    assert (runtime / "libtrtmc_model_blenderbot_small.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    output = tmp_path_factory.mktemp(FAMILY)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    _compare_tokenizer(
        directory, tokenizer, native_dir / "test_blenderbot_small_tokenizer", runtime, output
    )

    bundle = output / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=directory,
            output_path=bundle,
            family=FAMILY,
            task=MANIFEST["task"],
            backend="trt",
            precision=MANIFEST["precision"],
            max_sequence_length=MANIFEST["max_sequence_length"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        )
    )

    model, info = AutoModelForSeq2SeqLM.from_pretrained(
        directory,
        local_files_only=True,
        dtype=torch.float32,
        output_loading_info=True,
    )
    assert not any(info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys"))
    yield binary, native_dir, runtime, bundle, model.eval(), tokenizer


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_blenderbot_small_reference_e2e(case_name, request, tmp_path):
    import torch

    binary, native_dir, runtime, bundle, reference, tokenizer = request.getfixturevalue(
        "checkpoint"
    )
    case = CASES[case_name]
    prompt_file = ROOT / case["input_file"]
    prompt = prompt_file.read_text(encoding="utf-8")
    count = case["max_new_tokens"]
    record_evidence(
        "inputs", {"prompt": prompt, "input_file": prompt_file, "max_new_tokens": count}
    )
    record_evidence(
        "checkpoint",
        {
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
            "precision": "fp32",
        },
    )

    with evidence_stage("reference"), torch.inference_mode():
        source = tokenizer(prompt, return_tensors="pt")
        generated = reference.generate(
            **source,
            max_new_tokens=count,
            do_sample=False,
            num_beams=1,
            length_penalty=1.0,
        )[0]
        assert generated[0].item() == reference.generation_config.decoder_start_token_id
        reference_ids = generated[1:].tolist()
        reference_text = tokenizer.decode(
            reference_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
    assert reference_text.strip()
    assert reference_ids[-1] == reference.generation_config.eos_token_id
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})

    with evidence_stage("native"):
        native = _run_json(
            [
                binary,
                "run",
                bundle,
                "--runtime-root",
                runtime,
                "--prompt",
                prompt,
                "--max-new-tokens",
                count,
            ],
            runtime,
        )
    native_ids, native_text = native["token_ids"], native["text"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    expected = {"token_ids": reference_ids, "text": reference_text}
    _compare_output("CLI", native, expected, tmp_path)

    with evidence_stage("sdk"):
        sdk_c = _run_json(
            [native_dir / "test_blenderbot_small_sdk_c", bundle, runtime, prompt, count],
            runtime,
        )
        sdk_cpp = _run_json(
            [native_dir / "test_blenderbot_small_sdk_cpp", bundle, runtime],
            runtime,
            json.dumps(
                [
                    {"text": prompt, "max_new_tokens": count},
                    {"tokens": source.input_ids[0].tolist(), "max_new_tokens": count},
                ]
            ),
        )
        for label, sdk in zip(
            ("C SDK", "C++ SDK text", "C++ SDK token IDs"), [sdk_c, *sdk_cpp], strict=True
        ):
            assert sdk["task"] == MANIFEST["task"]
            _compare_output(label, sdk, expected, tmp_path)
