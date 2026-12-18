# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Clef checkpoint -> bundle -> C++ Task -> original per-option probabilities."""

import json

from tools.e2e_evidence import record_evidence, record_reference_comparison
from families.clef.tests.reporting import record_decision_input, record_decisions
import os
from functools import cache
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


ROOT = Path(__file__).parent
MANIFESTS = {
    manifest["name"]: manifest
    for path in sorted((ROOT / "manifests").glob("*.json"))
    for manifest in [json.loads(path.read_text())]
}


def _selection(config):
    return {
        name.strip()
        for option in ("--e2e-model", "--e2e-testcase")
        for value in (config.getoption(option, default=[]) or [])
        for name in str(value).split(",")
        if name.strip()
    }


@pytest.fixture(scope="module")
def clef_bundle(tmp_path_factory):
    """Build only selected checkpoints, once each, in separate model-owned bundles."""

    @cache
    def resolve(name):
        manifest = MANIFESTS[name]
        assert manifest["tensor_parallel_size"] == 1
        prefix = "TRTMC_" + name.upper().replace("-", "_")
        checkpoint = os.environ.get(prefix + "_CHECKPOINT")
        if checkpoint is None:
            from huggingface_hub import snapshot_download

            checkpoint = snapshot_download(manifest["hf_id"], revision=manifest["hf_revision"])
        checkpoint = Path(checkpoint)
        bundle_value = os.environ.get(prefix + "_BUNDLE")
        bundle = (
            Path(bundle_value)
            if bundle_value
            else tmp_path_factory.mktemp(name + "-bundle") / manifest["bundle"]
        )
        if bundle_value is None:
            from families.clef.cli import build

            build(
                model=str(checkpoint),
                output=bundle,
                max_sequence_length=manifest["max_sequence_length"],
            )
        assert bundle.is_file()
        return checkpoint, bundle

    return resolve


def _record_path(case, tmp_path):
    fixture = ROOT / case["inputs"]["document_path"]
    inputs = case["inputs"]
    if inputs.get("image_paths") or inputs.get("video_frame_paths"):
        document = json.loads(fixture.read_text())
        if inputs.get("image_paths"):
            document["images"] = [str(ROOT / path) for path in inputs["image_paths"]]
        if inputs.get("video_frame_paths"):
            document["videos"] = [
                [str(ROOT / path) for path in frames] for frames in inputs["video_frame_paths"]
            ]
        fixture = tmp_path / (case["name"] + ".json")
        fixture.write_text(json.dumps(document))
    return fixture


@pytest.fixture(scope="module")
def public_results(clef_sdk_probe, clef_bundle, request, tmp_path_factory):
    selected = _selection(request.config)
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()

    @cache
    def resolve(name):
        manifest = MANIFESTS[name]
        _, bundle = clef_bundle(name)
        root = tmp_path_factory.mktemp(name + "-public")
        cases = [case for case in manifest["testcases"]
                 if not selected or selected.intersection({"clef", name, case["name"]})]
        command = [str(clef_sdk_probe), str(bundle), str(runtime),
                   *(str(_record_path(case, root)) for case in cases)]
        results = json.loads(subprocess.check_output(command, text=True))
        return dict(zip((case["name"] for case in cases), results, strict=True))

    return resolve


@pytest.mark.parametrize(
    ("case_name", "manifest", "case"),
    [
        pytest.param(case["name"], manifest, case, id=case["name"])
        for manifest in MANIFESTS.values()
        for case in manifest["testcases"]
    ],
)
def test_e2e(case_name, manifest, case, request, tmp_path):
    assert manifest["precision"] == "bf16"
    selected = _selection(request.config)
    if not selected and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("real Clef E2E requires explicit selection")
    if selected and not selected.intersection({"clef", manifest["name"], case["name"]}):
        pytest.skip("Clef case was not selected")
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence("checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest.get("hf_revision")})
    record_evidence("thresholds", {"logits_atol": 0.125, "logits_rtol": 0.015, "probabilities_atol": 0.015, "probabilities_rtol": 0.01, "argmax": "exact equality"})
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    binary = request.getfixturevalue("clef_task_probe")
    checkpoint, bundle = request.getfixturevalue("clef_bundle")(manifest["name"])
    sys.path.insert(0, str(checkpoint))
    from joint_schema_model import (
        collate_records,
        encode_record,
        load_release_model,
        systemone_answer,
    )
    from families.clef.tests.media_fixtures import reference_record
    import torch

    fixture = _record_path(case, tmp_path)
    inputs = case["inputs"]
    record_evidence("inputs", {
        "document": fixture,
        "images": [ROOT / path for path in inputs.get("image_paths", [])],
        "video_frames": [[ROOT / path for path in frames] for frames in inputs.get("video_frame_paths", [])],
    })
    record = reference_record(fixture)
    record_decision_input(record)
    # Loading on CPU then moving the unchanged BF16 module avoids Transformers'
    # single 51 GiB allocator-warmup reservation. The complete reference forward
    # still runs on CUDA with the release's original operators and weights.
    model, processor = load_release_model(checkpoint, device="cpu")
    model = model.to("cuda")
    encoded = encode_record(processor.tokenizer, record, processor=processor)
    batch = collate_records([encoded], processor.tokenizer.pad_token_id, torch.device("cuda"))
    with torch.inference_mode():
        logits = [v.float().cpu().numpy() for v in model(batch)[0]]
    record_evidence("reference", {"logits": logits})
    del model, batch
    torch.cuda.empty_cache()
    command = [str(binary), str(bundle), str(runtime), str(fixture), "2"]
    native = json.loads(subprocess.check_output(command, text=True))
    record_evidence("native", native)
    assert not any(
        "python" in name.lower() or "torch" in name.lower() or "c10" in name.lower()
        for name in native["loaded_libraries"]
    )
    first = native["results"][0]
    record_evidence("native", first)
    reference_options = {}
    record_decisions(first, reference_options, logits, len(encoded.questions))
    public = request.getfixturevalue("public_results")(manifest["name"])[case["name"]]
    assert public["selected_task"] == case.get("selected_task", manifest["task"])
    assert public["scores"] == first["scores"] and public["response"] == first["response"]
    assert first["scores"] == native["results"][1]["scores"]
    assert first["response"]["usage"] == {
        "input_tokens": len(encoded.input_ids),
        "output_tokens": 0,
    }
    for question, reference, actual in zip(encoded.questions, logits, first["scores"], strict=True):
        assert actual["question_id"] == question.question_id
        assert actual["option_ids"] == list(question.option_ids)
        probabilities = torch.tensor(reference).softmax(-1).numpy()
        reference_options[question.question_id] = {
            "option_ids": list(question.option_ids), "probabilities": probabilities,
        }
        record_decisions(first, reference_options, logits, len(encoded.questions))
        np.testing.assert_allclose(actual["logits"], reference, atol=0.125, rtol=0.015)
        # The BF16 reference is itself up to 0.006 from its FP32 forward (0.016 on the
        # video cases), and TensorRT can land on the other side of the FP32 result, so a
        # 0.002 gate rejects accurate engines. Logits, argmax and answers stay checked
        # as before.
        np.testing.assert_allclose(actual["probabilities"], probabilities, atol=0.015, rtol=0.01)
        assert int(np.argmax(actual["probabilities"])) == int(np.argmax(probabilities))
        record_reference_comparison(
            f"Option argmax: {question.question_id}", actual,
            {"logits": reference, "probabilities": probabilities},
            [{"name": "option_argmax", "scope": "independent_reference",
              "actual": int(np.argmax(actual["probabilities"])), "operator": "==",
              "expected": int(np.argmax(probabilities)), "passed": True}],
        )
        assert first["response"]["answers"][question.question_id] == systemone_answer(
            record["questions"][question.question_id],
            dict(zip(question.option_ids, actual["probabilities"], strict=True)),
        )
    (tmp_path / "native.json").write_text(json.dumps(native, indent=2))
