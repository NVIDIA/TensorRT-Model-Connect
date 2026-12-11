# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete original-checkpoint chat generation through the native Task API."""

import json
import os
from pathlib import Path
import subprocess
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/mistral4-reap-89e-fp32.json").read_text())


def selected(config, case):
    models = {
        value.strip()
        for raw in config.getoption("--e2e-model") or []
        for value in raw.split(",")
        if value.strip()
    }
    cases = {
        value.strip()
        for raw in config.getoption("--e2e-testcase") or []
        for value in raw.split(",")
        if value.strip()
    }
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not models and not cases:
        return os.environ.get("TRTMC_E2E") == "1"
    return (not models or bool(models & {MANIFEST["family"], MANIFEST["name"], case["name"]})) and (
        not cases or case["name"] in cases
    )


def checkpoint_directory():
    explicit = os.environ.get("TRTMC_MISTRAL4_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def checkpoint():
    return checkpoint_directory()


@pytest.fixture(scope="module")
def bundle(checkpoint, tmp_path_factory):
    target = tmp_path_factory.mktemp("mistral4") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=target,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    return target


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    if not selected(request.config, case):
        pytest.skip("real E2E requires explicit selection")
    from transformers import AutoTokenizer

    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundle")
    data = {key: case[key] for key in ("prompt", "max_new_tokens")}
    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, fix_mistral_regex=True
    )
    if case["token_input"]:
        data["source_ids"] = tokenizer.encode(case["prompt"], add_special_tokens=False)
    source = tmp_path / "input.json"
    source.write_text(json.dumps(data))
    native = tmp_path / "native.json"
    reference = tmp_path / "reference.json"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(directory),
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
        },
    )
    with evidence_stage("native"):
        subprocess.run(
            [
                str(Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime) / "test_mistral4_sdk_cpp"),
                str(target),
                str(runtime),
                str(source),
                str(native),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=3600,
        )
    with evidence_stage("reference"):
        subprocess.run(
            [
                os.environ.get("TRTMC_MISTRAL4_REFERENCE_PYTHON", os.sys.executable),
                str(ROOT / "reference.py"),
                "--checkpoint",
                str(directory),
                "--input",
                str(source),
                "--output",
                str(reference),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=3600,
        )
    actual = json.loads(native.read_text())
    expected = json.loads(reference.read_text())
    record_evidence("thresholds", {"exact_generated_token_ids": True, "exact_text": True})
    with evidence_stage("compare"):
        assert expected == {"text": case["expected_text"], "token_ids": case["expected_ids"]}
        assert actual == expected
    record_evidence("native", {"output": str(native)})
    record_evidence("reference", expected)
