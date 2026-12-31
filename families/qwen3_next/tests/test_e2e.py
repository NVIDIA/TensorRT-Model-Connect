# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full checkpoint -> bundle -> native Task -> independent logit oracle."""

import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest

from families.qwen3_next.tests.checkpoint import (
    assert_bundle_checkpoint,
    assert_pinned_checkpoint,
    resolve_checkpoint,
)
from families.qwen3_next.tests.native import native_test_binary
from tools.e2e_evidence import evidence_stage, record_evidence


# The FP8 case reuses the published block-128 FP8 checkpoint. Its FP32 oracle
# runs the upstream layers on those exact dequantized weights.
CASES = {
    "qwen3-next-bf16-logits": ("qwen3-next-bf16.json", 150_000_000_000, None),
    "qwen3-next-fp8-logits": ("qwen3-next-fp8.json", 75_000_000_000, 100_000_000_000),
}


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    directory = Path(__file__).parent
    manifest_name, minimum_bytes, maximum_bytes = CASES[case_name]
    manifest = json.loads((directory / "manifests" / manifest_name).read_text())
    case = manifest["testcases"][0]
    assert case["name"] == case_name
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
    if selected and not selected.intersection({"qwen3_next", manifest["name"], case["name"]}):
        pytest.skip("Qwen3Next was not selected")
    if not selected and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("requires explicit Qwen3Next E2E selection")
    from tokenizers import Tokenizer
    import torch
    from tensorrt_model_connect import BuildRequest, build
    from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
    from families.qwen3_next.tests.reference import OfficialReference

    assert manifest["trust_remote_code"] is False
    assert case["reference_precision"] == "fp32"
    thresholds = json.loads((directory / "thresholds" / (case["name"] + ".json")).read_text())[
        "threshold_overrides"
    ]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence("thresholds", thresholds)
    with evidence_stage("checkpoint"):
        checkpoint = resolve_checkpoint(manifest, local_files_only=False)
        assert_pinned_checkpoint(checkpoint, manifest)
        record_evidence(
            "checkpoint", {"hf_id": manifest["hf_id"], "revision": manifest["hf_revision"]}
        )
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    binary = Path(os.environ["TRTMC_BINARY"])
    assert binary.is_file()
    assert (runtime / "libtrtmc_model_qwen3_next.so").is_file()
    family, support = resolve_family(load_model_metadata(checkpoint))
    assert family == "qwen3_next" and support.default_task == manifest["task"]
    # An explicitly supplied prebuilt artifact is validated below through its
    # provenance. Otherwise this direct E2E owns the complete public build call.
    quantization = manifest.get("quantization")
    supplied = os.environ.get(
        "TRTMC_QWEN3_NEXT_FP8_BUNDLE" if quantization == "fp8" else "TRTMC_QWEN3_NEXT_BUNDLE"
    )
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
                    quantization=manifest.get("quantization"),
                    max_sequence_length=manifest["max_sequence_length"],
                )
            )
    assert bundle.is_file() and bundle.stat().st_size > minimum_bytes
    # FP8 routed experts must stay 8-bit inside the engines.
    assert maximum_bytes is None or bundle.stat().st_size < maximum_bytes
    inspected = subprocess.run(
        [str(binary), "inspect", str(bundle)], check=True, capture_output=True, text=True
    )
    info = json.loads(inspected.stdout)
    assert info["family"] == "qwen3_next" and info["task"] == "text_generation"
    assert info["provenance"]["build"]["precision"] == manifest["precision"]
    assert info["provenance"]["build"]["quantization"] in (
        {None, "none"} if quantization is None else {quantization}
    )
    assert info["provenance"]["build"]["max_sequence_length"] == manifest["max_sequence_length"]
    assert info["provenance"]["build"]["tensor_parallel_size"] == manifest["tensor_parallel_size"]
    if supplied:
        assert_bundle_checkpoint(info, manifest)
    trace_binary = native_test_binary("qwen3_next_logits_trace")
    prefix = tmp_path / "native"
    with evidence_stage("native"):
        subprocess.run(
            [
                str(trace_binary),
                str(bundle),
                str(runtime),
                str(prefix),
                case["prompt"],
                str(case["max_new_tokens"]),
            ],
            check=True,
        )
        metadata = json.loads(prefix.with_suffix(".json").read_text())
        actual = np.fromfile(prefix.with_suffix(".f32"), dtype=np.float32).reshape(
            metadata["rows"], metadata["columns"]
        )
        record_evidence("native", {"trace": metadata, "logits": actual})
        assert metadata["request_replay"]
        tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        ids = tokenizer.encode(case["prompt"], add_special_tokens=False).ids
        assert ids == metadata["prompt_ids"], "native tokenization must match upstream exactly"
        assert np.isfinite(actual).all()
    with evidence_stage("reference"):
        threads = torch.get_num_threads()
        precision = torch.get_float32_matmul_precision()
        try:
            torch.set_num_threads(8)
            torch.set_float32_matmul_precision("highest")
            expected = OfficialReference(checkpoint).replay_fp32(ids, metadata["generated_ids"])
        finally:
            torch.set_float32_matmul_precision(precision)
            torch.set_num_threads(threads)
        assert np.isfinite(expected).all()
        record_evidence("reference", {"precision": case["reference_precision"], "logits": expected})
    assert tokenizer.decode(metadata["generated_ids"], skip_special_tokens=True) == metadata["text"]
    assert actual.shape == expected.shape
    relative = np.linalg.norm(actual - expected, axis=1) / np.maximum(
        np.linalg.norm(expected, axis=1), 1e-12
    )
    cosine = np.sum(actual * expected, axis=1) / np.maximum(
        np.linalg.norm(actual, axis=1) * np.linalg.norm(expected, axis=1), 1e-12
    )
    top1 = float(np.mean(actual.argmax(-1) == expected.argmax(-1)))
    evidence = {
        "checkpoint": manifest["hf_id"],
        "revision": manifest["hf_revision"],
        "relative_l2": relative.tolist(),
        "cosine_similarity": cosine.tolist(),
        "top1_agreement": top1,
        "reference_precision": case["reference_precision"],
        "reference_top1_ids": expected.argmax(-1).tolist(),
        "prompt": case["prompt"],
        "native": metadata,
    }
    (tmp_path / "comparison.json").write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2), flush=True)
    record_evidence("comparison", evidence)
    with evidence_stage("compare"):
        assert float(relative.max()) < thresholds["max_relative_l2"]
        assert float(cosine.min()) > thresholds["min_cosine_similarity"]
        assert top1 >= thresholds["min_top1_agreement"]
