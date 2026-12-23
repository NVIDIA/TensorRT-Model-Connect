# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline native continuations against the pinned Transformers checkpoint.

A BF16 or FP32 bundle must reproduce the greedy tokens of the Transformers model
in ``reference_precision`` (FP32 when the manifest omits it) exactly.
"""

import json
import os
import re
import subprocess
from pathlib import Path
from functools import cache

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence


_TEST_DIR = Path(__file__).resolve().parent
_FAMILY = "granitemoeshared"
_CASES = {}
for _manifest_file in sorted((_TEST_DIR / "manifests").glob("*.json")):
    _manifest = json.loads(_manifest_file.read_text(encoding="utf-8"))
    for _case in _manifest["testcases"]:
        assert _case["name"] not in _CASES
        _CASES[_case["name"]] = (_manifest, _case)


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
        if (
            re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
            and "case_name" in parameters
        ):
            cases.add(str(parameters["case_name"]))
    return cases


def _require_selected(case_name: str, manifest: dict, config, collected: set[str]) -> None:
    models, testcases = _selection(config)
    if os.environ.get("TRTMC_E2E") != "1" and not (models or testcases):
        pytest.skip("real family E2E requires TRTMC_E2E=1 or an explicit E2E selection")
    if models and not ({_FAMILY, manifest["name"], case_name} & models):
        if _FAMILY in models:
            pytest.fail(f"no {_FAMILY} case matches {models}")
        pytest.skip(f"{case_name} was not selected")
    if testcases and case_name not in testcases:
        # Testcases narrow the selection. When they share no case with what --e2e-model selects in this family, or,
        # without --e2e-model, with the E2E cases collected in this session, the selection is wrong, and it must not
        # pass by running none. A testcase of another family collected in this session skips here.
        selected = {
            name for name, (other, _) in _CASES.items() if {_FAMILY, other["name"], name} & models
        }
        if models and not selected & testcases:
            pytest.fail(
                f"--e2e-testcase {sorted(testcases)} matches none of the selected {_FAMILY} cases: {sorted(selected)}"
            )
        if not models and not testcases & collected:
            pytest.fail(
                f"--e2e-testcase {sorted(testcases)} matches no E2E case collected in this session"
            )
        pytest.skip(f"{case_name} was not selected")


def _checkpoint(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    # The pinned snapshot comes from the local Hugging Face cache only. The pre-merge runs offline with a cache that
    # holds just the snapshot's files, and a lookup that may reach the Hub (for example to list the revision's
    # files) fails there.
    hf_id, revision = manifest["hf_id"], manifest["hf_revision"]
    try:
        path = Path(snapshot_download(repo_id=hf_id, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError as error:
        raise AssertionError(
            f"{hf_id} at {revision} is not in the Hugging Face cache; download it first "
            f"(hf download {hf_id} --revision {revision})"
        ) from error
    assert (path / "config.json").is_file(), path
    return path


@pytest.fixture(scope="session")
def _bundles(tmp_path_factory) -> dict:
    return {"root": tmp_path_factory.mktemp("granitemoeshared-bundles")}


def _bundle(bundles: dict, manifest: dict, model_dir: Path) -> Path:
    """Builds each manifest's bundle once per session; cases reuse it."""
    path = bundles["root"] / manifest["bundle"]
    if not path.is_file():
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=path,
                family=_FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )
    assert path.is_file() and path.stat().st_size > 0, path
    return path


@cache
def _tokenizer_probe(build_dir):
    subprocess.run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--parallel",
            "4",
            "--target",
            "granitemoeshared_tokenizer_probe",
        ],
        check=True,
        timeout=120,
    )
    path = build_dir / "families" / _FAMILY / "granitemoeshared_tokenizer_probe"
    assert path.is_file(), path
    return path


def _native_prompt_ids(model_dir, prompt):
    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    request = [prompt, "ABC123 １２³, we're WE'RE\n你好", "x<fim_prefix>y", "before\U00040000after"]
    probe = subprocess.run(
        [str(_tokenizer_probe(build_dir)), str(model_dir / "tokenizer.json")],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    from tokenizers import Tokenizer

    reference = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    rows = json.loads(probe.stdout)
    assert len(rows) == len(request)
    for text, row in zip(request, rows, strict=True):
        expected_ids = reference.encode(text).ids
        assert row["ids"] == expected_ids
        assert row["text"] == reference.decode(expected_ids)
    return rows[0]["ids"]


def _reference(model_dir, prompt, max_new_tokens, precision):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "selected GraniteMoEShared E2E requires CUDA"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            dtype={"fp32": torch.float32, "bf16": torch.bfloat16}[precision],
            attn_implementation="eager",
        )
        .eval()
        .to("cuda")
    )
    input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    matmul_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with torch.inference_mode():
            output = model.generate(
                input_ids.to("cuda"),
                attention_mask=torch.ones_like(input_ids, device="cuda"),
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
    finally:
        torch.set_float32_matmul_precision(matmul_precision)
    sequence = output[0, input_ids.shape[1] :].tolist()
    return (
        input_ids[0].tolist(),
        sequence,
        tokenizer.decode(sequence, skip_special_tokens=True, clean_up_tokenization_spaces=False),
    )


@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_e2e(case_name, request, _bundles, tmp_path):
    manifest, case = _CASES[case_name]
    _require_selected(case_name, manifest, request.config, _collected_cases(request.session.items))
    binary = Path(os.environ.get("TRTMC_BINARY", ""))
    runtime_root = Path(os.environ.get("TRTMC_RUNTIME_ROOT", ""))
    assert binary.is_file() and os.access(binary, os.X_OK), "selected E2E requires TRTMC_BINARY"
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file(), "TRTMC_RUNTIME_ROOT"
    assert (runtime_root / f"libtrtmc_model_{_FAMILY}.so").is_file(), "TRTMC_RUNTIME_ROOT"

    prompt_source = _TEST_DIR / "data" / case["prompt_file"]
    input_file = tmp_path / prompt_source.name
    # The repository stores a final newline, while the model completes the return expression.
    input_file.write_bytes(prompt_source.read_bytes().removesuffix(b"\n"))
    prompt = input_file.read_text(encoding="utf-8")
    assert prompt.endswith("return")
    record_evidence("inputs", {"prompt": prompt, "prompt_file": input_file})
    model_dir = _checkpoint(manifest)
    native_prompt_ids = _native_prompt_ids(model_dir, prompt)
    bundle = _bundle(_bundles, manifest, model_dir)
    argv = [
        str(binary),
        "run",
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        "--prompt",
        prompt,
        "--max-new-tokens",
        str(case["max_new_tokens"]),
        "--temperature",
        "0",
    ]
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    native_ids, native_text = payload["token_ids"], payload["text"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    assert len(native_ids) >= 2, "the case must exercise decoding beyond prefill"
    assert len(native_prompt_ids) >= case["min_prompt_tokens"]
    prompt_ids, reference_ids, reference_text = _reference(
        model_dir, prompt, case["max_new_tokens"], manifest.get("reference_precision", "fp32")
    )
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    native_path = tmp_path / "native.json"
    reference_path = tmp_path / "reference.json"
    native_path.write_text(
        json.dumps({"prompt_ids": native_prompt_ids, "token_ids": native_ids, "text": native_text}),
        encoding="utf-8",
    )
    reference_path.write_text(
        json.dumps({"prompt_ids": prompt_ids, "token_ids": reference_ids, "text": reference_text}),
        encoding="utf-8",
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": int(matches),
                    "operator": "==",
                    "expected": 1,
                    "passed": matches,
                }
                for name, label, matches in (
                    ("prompt_ids", "Prompt IDs match", native_prompt_ids == prompt_ids),
                    ("token_ids", "Generated IDs match", native_ids == reference_ids),
                    ("text", "Decoded text matches", native_text == reference_text),
                )
            ],
        },
    )

    assert native_prompt_ids == prompt_ids
    assert native_ids == reference_ids
    assert native_text == reference_text
