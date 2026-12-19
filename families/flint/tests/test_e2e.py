# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full checkpoint -> bundle -> native Task -> independent logit oracle."""

import json
import os
from pathlib import Path
import subprocess
import struct
import numpy as np
import pytest

from families.flint.tests.inputs import MANIFEST, checkpoint_dir, checkpoint_tools
from tools.e2e_evidence import evidence_stage, record_evidence

CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def logit_metrics(actual, expected):
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    relative = np.linalg.norm(actual - expected, axis=1) / np.maximum(
        np.linalg.norm(expected, axis=1), 1e-12
    )
    cosine = np.sum(actual * expected, axis=1) / np.maximum(
        np.linalg.norm(actual, axis=1) * np.linalg.norm(expected, axis=1), 1e-12
    )
    return {
        "relative_l2": relative.tolist(),
        "cosine_similarity": cosine.tolist(),
        "top1_agreement": float(np.mean(actual.argmax(-1) == expected.argmax(-1))),
    }


def assert_logit_metrics(metrics, thresholds):
    assert max(metrics["relative_l2"]) < thresholds["max_relative_l2"]
    assert min(metrics["cosine_similarity"]) > thresholds["min_cosine_similarity"]
    assert metrics["top1_agreement"] >= thresholds["min_top1_agreement"]


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_flint_e2e(request, tmp_path, case_name):
    directory = Path(__file__).parent
    manifest = MANIFEST
    case = CASES[case_name]
    values = (request.config.getoption("--e2e-model", default=[]) or []) + (
        request.config.getoption("--e2e-testcase", default=[]) or []
    )
    selected = {item.strip() for value in values for item in value.split(",") if item.strip()}
    models_file = request.config.getoption("--e2e-models-file", default=None)
    if models_file:
        selected.update(
            line.strip()
            for line in Path(models_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if selected and not selected.intersection({"flint", manifest["name"], case["name"]}):
        pytest.skip("Flint was not selected")
    if not selected and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("requires explicit Flint E2E selection")
    record_evidence("inputs", {"manifest": manifest, "case": case, "prompt": case["prompt"]})
    record_evidence(
        "checkpoint",
        {
            "repo_id": manifest["hf_id"],
            "revision": manifest["hf_revision"],
            "precision": manifest["precision"],
            "trust_remote_code": manifest["trust_remote_code"],
        },
    )
    from tokenizers import Tokenizer
    import torch
    from tensorrt_model_connect import BuildRequest, build
    from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
    from families.flint.reference.equations import Reference

    assert manifest["trust_remote_code"] is False
    assert case["reference_precision"] == manifest["precision"]
    thresholds = json.loads((directory / "thresholds" / (case["name"] + ".json")).read_text())[
        "threshold_overrides"
    ]
    record_evidence("thresholds", thresholds)
    with evidence_stage("checkpoint"):
        checkpoint = checkpoint_dir()
        # These local-dir download receipts identify every fetched shard's commit;
        # a manually supplied checkpoint must provide the same pinned receipts.
        if checkpoint.parent.name == "snapshots":
            assert checkpoint.name == manifest["hf_revision"]
        else:
            for filename in [
                "config.json",
                "model.safetensors.index.json",
                *sorted(path.name for path in checkpoint.glob("*.safetensors")),
            ]:
                receipt = checkpoint / ".cache/huggingface/download" / (filename + ".metadata")
                assert receipt.read_text().splitlines()[0] == manifest["hf_revision"]
    runtime, binary, trace_binary, c_binary, cpp_binary = checkpoint_tools()
    assert (runtime / "libtrtmc_model_flint.so").is_file()
    family, support = resolve_family(load_model_metadata(checkpoint))
    assert family == "flint" and support.default_task == manifest["task"]
    # An explicitly supplied prebuilt artifact is validated below through its
    # provenance. Otherwise this direct E2E owns the complete public build call.
    supplied = os.environ.get("TRTMC_FLINT_BUNDLE")
    bundle = Path(supplied) if supplied else tmp_path / manifest["bundle"]
    if not supplied:
        with evidence_stage("build"):
            build(
                BuildRequest(
                    model_dir=checkpoint,
                    output_path=bundle,
                    family=family,
                    task=manifest["task"],
                    precision=manifest["precision"],
                    max_sequence_length=manifest["max_sequence_length"],
                )
            )
    assert bundle.is_file() and bundle.stat().st_size > 70_000_000_000
    inspected = subprocess.run(
        [str(binary), "inspect", str(bundle)], check=True, capture_output=True, text=True
    )
    info = json.loads(inspected.stdout)
    assert info["family"] == "flint" and info["task"] == manifest["task"]
    assert info["provenance"]["build"]["precision"] == manifest["precision"]
    assert info["provenance"]["build"]["max_sequence_length"] == manifest["max_sequence_length"]
    assert info["provenance"]["build"]["tensor_parallel_size"] == manifest["tensor_parallel_size"]
    record_evidence("bundle", {"path": str(bundle), "info": info, "prebuilt": bool(supplied)})
    prefix = tmp_path / "native"
    command = [
        str(trace_binary),
        str(bundle),
        str(runtime),
        str(prefix),
        case["prompt"],
        str(case["max_new_tokens"]),
    ]
    record_evidence("commands", {"native": command})
    with evidence_stage("native"):
        subprocess.run(command, check=True)
        metadata = json.loads(prefix.with_suffix(".json").read_text())
        actual = np.fromfile(prefix.with_suffix(".f32"), dtype=np.float32).reshape(
            metadata["rows"], metadata["columns"]
        )
    record_evidence(
        "native",
        {
            **metadata,
            "token_ids": metadata["generated_ids"],
            "logits": actual,
        },
    )
    assert metadata["request_replay"]
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    ids = tokenizer.encode(case["prompt"], add_special_tokens=False).ids
    assert ids == metadata["prompt_ids"], "native tokenization must match upstream exactly"
    assert metadata["text"] == tokenizer.decode(
        metadata["generated_ids"], skip_special_tokens=True
    ), "native generated text must match independent decoding"
    assert np.isfinite(actual).all()
    torch.set_num_threads(8)
    # Teacher forcing uses exactly the native prefix at every compared step.
    tokens = ids + metadata["generated_ids"][:-1]
    with evidence_stage("reference"):
        reference = Reference(checkpoint)
        expected = np.stack(
            [row for i, row in enumerate(reference.logits_for_tokens(tokens)) if i >= len(ids) - 1]
        )
    reference_ids = expected.argmax(-1).tolist()
    record_evidence(
        "reference",
        {
            "mode": "teacher_forced",
            "implementation": "families/flint/tests/reference.py",
            "precision": case["reference_precision"],
            "prefix_token_ids": tokens,
            "token_ids": reference_ids,
            "text": tokenizer.decode(reference_ids, skip_special_tokens=True),
            "logits": expected,
        },
    )
    with evidence_stage("compare"):
        metrics = logit_metrics(actual, expected)
    record_evidence("metrics", metrics)
    evidence = {
        "checkpoint": manifest["hf_id"],
        "revision": manifest["hf_revision"],
        **metrics,
        "native": metadata,
    }
    comparison = tmp_path / "comparison.json"
    comparison.write_text(json.dumps(evidence, indent=2))
    record_evidence("comparison_json", comparison)
    print(json.dumps(evidence, indent=2), flush=True)
    with evidence_stage("compare"):
        assert_logit_metrics(metrics, thresholds)
    with evidence_stage("public_sdk"):
        fixture = tmp_path / "continuation.json"
        fixture.write_text(json.dumps({
            "prompt_ids": ids, "generated_ids": reference_ids,
            "text": tokenizer.decode(reference_ids, skip_special_tokens=True),
            "max_new_tokens": case["max_new_tokens"],
        }))
        text = tokenizer.decode(reference_ids, skip_special_tokens=True).encode("utf-8")
        c_fixture = tmp_path / "continuation.bin"
        c_fixture.write_bytes(struct.pack("=4I", len(ids), len(reference_ids), len(text), case["max_new_tokens"])
                              + np.asarray(ids, dtype=np.int32).tobytes()
                              + np.asarray(reference_ids, dtype=np.int32).tobytes() + text)
        subprocess.run([str(c_binary), str(bundle), str(runtime), str(c_fixture)], check=True)
        subprocess.run([str(cpp_binary), str(bundle), str(runtime), case["prompt"], str(fixture)], check=True)
        record_evidence("public_sdk", {"c11_token_ids": reference_ids, "cpp17_text_and_token_ids": reference_ids})
