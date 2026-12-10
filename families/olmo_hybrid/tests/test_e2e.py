# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline BF16 parity through the public text continuation task."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools.ci.environment import prepared_python
from tools.e2e_evidence import evidence_stage, record_evidence


_DIR = Path(__file__).resolve().parent
_MANIFEST = json.loads((_DIR / "manifests" / "olmo-hybrid-7b.json").read_text(encoding="utf-8"))
_CASES = {case["name"]: case for case in _MANIFEST["testcases"]}


@pytest.fixture(scope="module")
def _bundle(tmp_path_factory):
    from huggingface_hub import snapshot_download

    from tensorrt_model_connect.build import BuildRequest, build

    assert _MANIFEST["tensor_parallel_size"] == 1
    model_dir = Path(snapshot_download(
        repo_id=_MANIFEST["hf_id"], revision=_MANIFEST["hf_revision"], local_files_only=True,
    ))
    path = tmp_path_factory.mktemp("olmo-hybrid") / _MANIFEST["bundle"]
    build(BuildRequest(
        model_dir=model_dir, output_path=path, family=_MANIFEST["family"], task=_MANIFEST["task"],
        precision=_MANIFEST["precision"], max_sequence_length=_MANIFEST["max_sequence_length"],
    ))
    assert path.is_file() and path.stat().st_size
    return path, model_dir


def _reference_interpreter() -> Path:
    if _MANIFEST["reference_environment"] != "isolated":
        raise ValueError("Olmo Hybrid E2E requires an isolated reference environment")
    return prepared_python(_DIR.parents[2], _MANIFEST["family"], dict(os.environ))


def _reference(interpreter: Path, model_dir: Path, prompt: Path, maximum: int) -> dict:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return _run_json(
        [str(interpreter), str(_DIR / "transformers_reference.py"), str(model_dir), str(prompt), str(maximum)],
        env=env,
    )


def _run_json(command, *, env=None):
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600, env=env)
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def _selected(config, case_name: str) -> bool:
    def values(option):
        return {name.strip() for group in config.getoption(option, default=[]) or [] for name in group.split(",")}

    cases = values("--e2e-testcase")
    models = values("--e2e-model")
    path = config.getoption("--e2e-models-file", default=None)
    if path:
        models |= {
            line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    if cases and case_name not in cases:
        return False
    if models:
        return bool({_MANIFEST["family"], _MANIFEST["name"], case_name} & models)
    return bool(cases) or os.environ.get("TRTMC_E2E") == "1"


@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_e2e(case_name: str, request, tmp_path: Path) -> None:
    if not _selected(request.config, case_name):
        pytest.skip("Olmo Hybrid real-checkpoint E2E case was not selected")
    reference_python = _reference_interpreter()
    case = _CASES[case_name]
    maximum = case["max_new_tokens"]
    feed = tmp_path / case["prompt_file"]
    feed.write_bytes((_DIR / "data" / case["prompt_file"]).read_bytes().removesuffix(b"\n"))
    prompt = feed.read_bytes().decode("utf-8")
    record_evidence("inputs", {"prompt": prompt, "prompt_file": feed, "max_new_tokens": maximum})
    with evidence_stage("build"):
        bundle, model_dir = request.getfixturevalue("_bundle")
    with evidence_stage("native"):
        native = _run_json([
            os.environ["TRTMC_BINARY"], "run", str(bundle), "--runtime-root", os.environ["TRTMC_RUNTIME_ROOT"],
            "--prompt", prompt, "--max-new-tokens", str(maximum), "--temperature", "0",
        ])
    with evidence_stage("reference"):
        reference = _reference(reference_python, model_dir, feed, maximum)
    native_ids, native_text = native["token_ids"], native["text"]
    reference_ids, reference_text = reference["token_ids"], reference["text"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    assert native_ids == reference_ids
    assert native_text == reference_text
    assert native_text.strip() == case["expected"]
