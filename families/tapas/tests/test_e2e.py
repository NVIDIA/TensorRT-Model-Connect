# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import struct
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect.build import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).resolve().parent
FAMILY = "tapas"
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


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
    chosen = [
        name
        for name, (manifest, _) in CASES.items()
        if (not models or models & {FAMILY, manifest["name"], name})
        and (not testcases or name in testcases)
    ]
    own_model = bool(models & {FAMILY, *(manifest["name"] for manifest in MANIFESTS), *CASES})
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
def built_bundles(tmp_path_factory):
    """Build each manifest's bundle once and return ``(bundle, model_dir)`` per manifest name."""
    from huggingface_hub import snapshot_download

    built = {}

    def get(manifest):
        if manifest["name"] not in built:
            assert manifest["family"] == FAMILY
            model_dir = Path(
                snapshot_download(
                    repo_id=manifest["hf_id"],
                    revision=manifest["hf_revision"],
                    local_files_only=True,
                )
            )
            bundle = tmp_path_factory.mktemp(FAMILY) / manifest["bundle"]
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=model_dir,
                        output_path=bundle,
                        family=FAMILY,
                        task=manifest["task"],
                        precision=manifest["precision"],
                        max_sequence_length=manifest["max_sequence_length"],
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                        quantization=manifest.get("quantization"),
                    )
                )
            built[manifest["name"]] = bundle, model_dir
        return built[manifest["name"]]

    return get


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


# Largest absolute error of the engine's cell, column and aggregation scores against the
# Transformers fp32 scores (cell scores are divided by the checkpoint temperature, 0.035),
# per variant (precision, or quantization when quantized). fp32 is checked by the answer.
_MAX_SCORE_ERROR = {
    "fp16": {"cell": 2.0, "column": 0.5, "aggregation": 0.5},
    # FP8 reaches 17 / 2.2 / 0.04 on the two questions; activation scales x0.1 or x0.3
    # change the answers or exceed these bounds.
    "fp8": {"cell": 40.0, "column": 5.0, "aggregation": 2.0},
}


def _variant(manifest):
    quantization = manifest.get("quantization")
    return manifest["precision"] if quantization in (None, "none") else quantization


def _read_bundle_section(bundle_path: Path, section_name: str) -> bytes:
    with bundle_path.open("rb") as handle:
        assert handle.read(8) == b"BUNDLE\x01\x00"
        (header_len,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(header_len).decode("utf-8"))
        entry = header["sections"][section_name]
        handle.seek(16 + header_len + int(entry["offset"]))
        return handle.read(int(entry["length"]))


def score_errors(bundle, model_dir, question, context):
    """Largest error of the bundle engine's scores against Transformers on the same features.

    The Transformers tokenizer encodes the request padded to the engine length; a hook on the
    position embedding reads the per-cell position IDs the model computes, so both see the
    same inputs.
    """
    import pandas as pd
    import tensorrt as trt
    import torch
    import transformers.models.tapas.modeling_tapas as modeling
    from transformers import TapasForQuestionAnswering, TapasTokenizer

    from families.tapas.config import TYPE_VOCAB_SIZES

    length = json.loads(_read_bundle_section(bundle, "runtime.json"))["sequence_length"]
    data = json.loads(context)
    table = pd.DataFrame(data["rows"], columns=data["columns"])
    tokenizer = TapasTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = TapasForQuestionAnswering.from_pretrained(model_dir, local_files_only=True).eval()
    encoded = tokenizer(
        table=table, queries=question, padding="max_length", max_length=length, return_tensors="pt"
    )
    seen = {}
    model.tapas.embeddings.position_embeddings.register_forward_pre_hook(
        lambda _module, inputs: seen.__setitem__("positions", inputs[0])
    )
    model.tapas.encoder.register_forward_hook(
        lambda _module, _inputs, output: seen.__setitem__("hidden", output.last_hidden_state)
    )
    with torch.inference_mode():
        result = model(**encoded)
        hidden = seen["hidden"][0]
        expected = {
            "cell_scores": modeling.compute_token_logits(
                seen["hidden"], model.config.temperature, model.output_weights, model.output_bias
            )[0],
            "column_scores": hidden @ model.column_output_weights + model.column_output_bias,
            "aggregation_scores": result.logits_aggregation[0],
        }
    feeds = {
        "input_ids": encoded["input_ids"][0],
        "position_ids": seen["positions"][0],
        "attention_bias": torch.where(encoded["attention_mask"][0] > 0, 0.0, -1.0e9).reshape(
            1, 1, length
        ),
    }
    for index in range(len(TYPE_VOCAB_SIZES)):
        feeds[f"type_{index}"] = encoded["token_type_ids"][0, :, index]
    plan = _read_bundle_section(bundle, "engine.plan")
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    execution = engine.create_execution_context()
    device = {
        name: value.to("cuda", torch.float32 if name == "attention_bias" else torch.int32)
        for name, value in feeds.items()
    }
    outputs = {name: torch.empty(value.shape, device="cuda") for name, value in expected.items()}
    for name, value in {**device, **outputs}.items():
        execution.set_tensor_address(name, value.data_ptr())
    stream = torch.cuda.Stream()
    assert execution.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    active = encoded["attention_mask"][0].bool()
    errors = {}
    for name, value in outputs.items():
        actual = value.cpu()
        assert torch.isfinite(actual).all(), name
        difference = (actual - expected[name].float()).abs()
        key = name.removesuffix("_scores")
        errors[key] = float(
            difference[active].max() if difference.shape == active.shape else difference.max()
        )
    return errors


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


@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@covers_variant(precision="fp16", quantization="fp8")
def test_official_checkpoint_e2e(case_name, built_bundles):
    manifest, case = CASES[case_name]
    question = case["prompt"]
    context = (ROOT / "data" / case["context_file"]).read_text(encoding="utf-8")
    record_evidence(
        "inputs",
        {"prompt": f"{question}\n\n{context}", "table_file": case["context_file"]},
    )
    bundle, model_dir = built_bundles(manifest)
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
    variant = _variant(manifest)
    if variant in _MAX_SCORE_ERROR:
        with evidence_stage("parity"):
            errors = score_errors(bundle, model_dir, question, context)
        record_evidence("parity", errors)
        print(f"{case_name} score errors: {errors}")
        for name, bound in _MAX_SCORE_ERROR[variant].items():
            assert errors[name] <= bound, f"{name} score error {errors[name]:.4f} > {bound}"

    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    for language in ("c", "cpp"):
        sdk_text = _native(
            build_dir / f"test_tapas_sdk_{language}", bundle, runtime_root, question, context
        )
        record_evidence(f"sdk_{language}", {"text": sdk_text})
        assert sdk_text == reference_text
