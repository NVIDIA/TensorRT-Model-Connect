# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect.build import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).resolve().parent
FAMILY = "tapas"
MANIFEST = json.loads(
    (ROOT / "manifests/tapas-base-finetuned-wtq.json").read_text(encoding="utf-8")
)
CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def _filters(config, option):
    return {
        field.strip()
        for raw in config.getoption(option) or []
        for field in raw.split(",")
        if field.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _filters(config, "--e2e-model")
    model_file = config.getoption("--e2e-models-file")
    if model_file:
        models.update(
            line
            for raw in Path(model_file).read_text(encoding="utf-8").splitlines()
            if (line := raw.strip()) and not line.startswith("#")
        )
    testcases = _filters(config, "--e2e-testcase")
    own_model = bool(models & {FAMILY, MANIFEST["name"], *CASES})
    chosen = [
        name for name in CASES if (not models or own_model) and (not testcases or name in testcases)
    ]
    if (models or testcases) and chosen:
        metafunc.parametrize("case_name", chosen)
        return
    if own_model:
        raise pytest.UsageError("Explicit TAPAS E2E selection matched no testcase")
    metafunc.parametrize(
        "case_name",
        [pytest.param(None, marks=pytest.mark.skip(reason="TAPAS E2E was not selected"))],
    )


@pytest.fixture(scope="module")
def bundle_and_checkpoint(tmp_path_factory):
    from huggingface_hub import snapshot_download

    assert MANIFEST["family"] == FAMILY
    model_dir = Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    bundle = tmp_path_factory.mktemp(FAMILY) / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=FAMILY,
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    return bundle, model_dir


def reference_answer(model_dir, question, context):
    import pandas as pd
    import torch
    from transformers import TapasForQuestionAnswering, TapasTokenizer

    data = json.loads(context)
    table = pd.DataFrame(data["rows"], columns=data["columns"])
    tokenizer = TapasTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = TapasForQuestionAnswering.from_pretrained(model_dir, local_files_only=True).eval()
    encoded = tokenizer(table=table, queries=question, return_tensors="pt")
    with torch.inference_mode():
        result = model(**encoded)
    coordinates, operators = tokenizer.convert_logits_to_predictions(
        encoded, result.logits, result.logits_aggregation
    )
    assert len(coordinates) == len(operators) == 1
    operator = model.config.aggregation_labels[operators[0]]
    cells = [table.iat[row, col] for row, col in coordinates[0]]
    return ("" if operator == "NONE" else f"{operator} > ") + ", ".join(cells)


def _native(binary, bundle, runtime_root, question, context, *, cli=False):
    arguments = [str(bundle), str(runtime_root), question, context]
    if cli:
        arguments = [
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime_root),
            "--prompt",
            question,
            "--context",
            context,
        ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH")) if value
    )
    completed = subprocess.run(
        [str(binary), *arguments],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    return json.loads(completed.stdout)["text"] if cli else completed.stdout


def test_official_checkpoint_e2e(case_name, bundle_and_checkpoint):
    case = CASES[case_name]
    question = case["prompt"]
    context = (ROOT / "data" / case["context_file"]).read_text(encoding="utf-8")
    record_evidence(
        "inputs",
        {"prompt": f"{question}\n\n{context}", "table_file": case["context_file"]},
    )
    bundle, model_dir = bundle_and_checkpoint
    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    binary = Path(os.environ["TRTMC_BINARY"])
    with evidence_stage("native"):
        native_text = _native(binary, bundle, runtime_root, question, context, cli=True)
    record_evidence("native", {"text": native_text})
    with evidence_stage("reference"):
        reference_text = reference_answer(model_dir, question, context)
    record_evidence("reference", {"reference_text": reference_text})
    assert reference_text == case["expected_answer"]
    assert native_text == reference_text

    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    for language in ("c", "cpp"):
        sdk_text = _native(
            build_dir / f"test_tapas_sdk_{language}", bundle, runtime_root, question, context
        )
        record_evidence(f"sdk_{language}", {"text": sdk_text})
        assert sdk_text == reference_text
