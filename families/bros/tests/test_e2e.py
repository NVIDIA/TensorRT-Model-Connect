# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned BROS features through the document Task and structured-input CLI."""

import gc
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFESTS = {
    case["name"]: (manifest, case)
    for manifest in (
        json.loads(path.read_text())
        for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
    )
    for case in manifest["testcases"]
}
# Every manifest pins the same checkpoint revision.
MANIFEST = MANIFESTS["bros-base-uncased-fp32"][0]


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = set(), set()
    for value in metafunc.config.getoption("--e2e-model"):
        models.update(value.split(","))
    file = metafunc.config.getoption("--e2e-models-file")
    if file:
        models.update(Path(file).read_text().splitlines())
    for value in metafunc.config.getoption("--e2e-testcase"):
        cases.update(value.split(","))
    selected = bool(models or cases)
    parameters = []
    for name, (manifest, case) in MANIFESTS.items():
        if models and not models.intersection({"bros", manifest["name"], name}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select BROS E2E explicitly")]
        parameters.append(pytest.param(name, id=name, marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_BROS_MODEL_DIR"):
        return Path(path), None
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    return path, MANIFEST["hf_revision"]


def fixtures(root):
    from transformers import BertTokenizer

    tokenizer = BertTokenizer.from_pretrained(root, local_files_only=True)

    def page(words, locations, mask=False):
        encoded = tokenizer(words, is_split_into_words=True, truncation=True, max_length=128)
        word_ids = encoded.word_ids()
        boxes = [locations[word] if word is not None else [0, 0, 0, 0] for word in word_ids]
        result = dict(token_ids=encoded["input_ids"], boxes=boxes)
        if mask:
            result["attention_mask"] = encoded["attention_mask"]
            result["attention_mask"][-2] = 0
            result["token_type_ids"] = [int(i > len(word_ids) // 2) for i in range(len(word_ids))]
        return result

    words = [
        "Invoice",
        "Number",
        "INV-0042",
        "Date",
        "2026-11-13",
        "Subtotal",
        "$120.00",
        "Tax",
        "$9.60",
        "Total",
        "$129.60",
    ]
    locations = [
        [
            0.05 + (i % 2) * 0.45,
            0.04 + (i // 2) * 0.13,
            0.42 + (i % 2) * 0.45,
            0.12 + (i // 2) * 0.13,
        ]
        for i in range(len(words))
    ]
    first = page(words, locations)
    shifted = page(words, [[x0, 1 - y1, x1, 1 - y0] for x0, y0, x1, y1 in locations])
    words2 = "Please send the updated invoice to the accounting department before the end of November. Include the customer reference and the complete shipping address. Café receipt total: 129.60 dollars.".split()
    locations2 = [
        [
            0.03 + (i % 6) * 0.15,
            0.03 + (i // 6) * 0.12,
            0.16 + (i % 6) * 0.15,
            0.11 + (i // 6) * 0.12,
        ]
        for i in range(len(words2))
    ]
    third = page(words2, locations2, mask=True)
    long_words = ["invoice", "total", "amount", "paid"] * 40
    positions = [
        [
            0.02 + (i % 10) * 0.095,
            0.02 + (i // 10) * 0.05,
            0.10 + (i % 10) * 0.095,
            0.06 + (i // 10) * 0.05,
        ]
        for i in range(len(long_words))
    ]
    boundary = page(long_words, positions)
    assert len(boundary["token_ids"]) == 128
    return [first, shifted, third, boundary, first]


def reference(root, requests, tmp_path):
    import torch
    from transformers import BrosModel

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # The published checkpoint predates the upstream bbox-module rename.
    mapping = {
        "embeddings.bbox_projection.weight": "bbox_embeddings.bbox_projection.weight",
        "embeddings.bbox_sinusoid_emb.x_pos_emb.inv_freq": "bbox_embeddings.bbox_sinusoid_emb.x_pos_emb.inv_freq",
        "embeddings.bbox_sinusoid_emb.y_pos_emb.inv_freq": "bbox_embeddings.bbox_sinusoid_emb.y_pos_emb.inv_freq",
    }
    model, info = BrosModel.from_pretrained(
        root,
        dtype=torch.float32,
        trust_remote_code=MANIFEST["trust_remote_code"],
        key_mapping=mapping,
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    assert set(info["unexpected_keys"]) == {"embeddings.bbox_sinusoid_emb.inv_freq"}
    raw = torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True)
    loaded = model.state_dict()
    for name, value in raw.items():
        if name == "embeddings.bbox_sinusoid_emb.inv_freq":
            continue
        assert torch.equal(value, loaded[mapping.get(name, name)]), name
    model = model.cuda().eval()
    results = []
    with torch.inference_mode():
        for i, request in enumerate(requests):
            inputs = dict(
                input_ids=torch.tensor([request["token_ids"]], device="cuda"),
                bbox=torch.tensor([request["boxes"]], device="cuda", dtype=torch.float32),
            )
            for key in ("attention_mask", "token_type_ids"):
                if key in request:
                    inputs[key] = torch.tensor([request[key]], device="cuda")
            output = model(**inputs)
            tokens = output.last_hidden_state.cpu().numpy()[0]
            pooled = output.pooler_output.cpu().numpy()[0]
            np.savez(tmp_path / f"reference-{i}.npz", token_features=tokens, pooled_features=pooled)
            results.append(
                dict(
                    token_features=tokens.reshape(-1).tolist(),
                    pooled_features=pooled.tolist(),
                    tokens=len(request["token_ids"]),
                    dim=768,
                )
            )
    assert not np.allclose(
        results[0]["token_features"], results[1]["token_features"], atol=1e-4, rtol=0
    )
    del model, loaded, raw, inputs, output
    gc.collect()
    torch.cuda.empty_cache()
    return results


def _row_relative_error(observed, wanted):
    """Largest L2 error of one token row relative to the reference row's norm."""
    observed = np.asarray(observed, dtype=np.float64).reshape(-1, 768)
    wanted = np.asarray(wanted, dtype=np.float64).reshape(-1, 768)
    difference = np.linalg.norm(observed - wanted, axis=1)
    return float((difference / np.linalg.norm(wanted, axis=1)).max())


def _compare(case, observed, wanted):
    """Check one request's token and pooled features against the FP32 reference."""
    assert observed["tokens"] == wanted["tokens"] and observed["dim"] == wanted["dim"]
    if "max_row_relative_error" not in case:
        np.testing.assert_allclose(
            observed["token_features"],
            wanted["token_features"],
            atol=case["features_atol"],
            rtol=case["features_rtol"],
        )
        np.testing.assert_allclose(
            observed["pooled_features"],
            wanted["pooled_features"],
            atol=case["pooled_atol"],
            rtol=case["features_rtol"],
        )
        return None
    # A 16-bit or quantized bundle is bounded per token row, per element and on the pooled vector.
    tokens = np.asarray(observed["token_features"], dtype=np.float64)
    pooled = np.asarray(observed["pooled_features"], dtype=np.float64)
    wanted_pooled = np.asarray(wanted["pooled_features"], dtype=np.float64)
    errors = dict(
        max_abs_error=float(np.abs(tokens - np.asarray(wanted["token_features"])).max()),
        max_row_relative_error=_row_relative_error(tokens, wanted["token_features"]),
        pooled_relative_error=float(
            np.linalg.norm(pooled - wanted_pooled) / np.linalg.norm(wanted_pooled)
        ),
    )
    print(f"bros {case['name']} {observed['tokens']} tokens: {errors}", flush=True)
    assert np.isfinite(tokens).all() and np.isfinite(pooled).all()
    assert errors["max_abs_error"] <= case["max_abs_error"], errors
    assert errors["max_row_relative_error"] <= case["max_row_relative_error"], errors
    assert errors["pooled_relative_error"] <= case["max_pooled_relative_error"], errors
    return errors


def test_official_checkpoint_e2e(case_name, tmp_path):
    from families.bros.tests.math_check import check_stages

    manifest, case = MANIFESTS[case_name]
    assert manifest["hf_revision"] == MANIFEST["hf_revision"]
    assert case["reference_precision"] == "fp32"
    check_stages()
    root, revision = checkpoint()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    command = ["cmake", "--build", str(native_build), "--target", "test_bros_sdk_cpp"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=1800)
    binary = os.environ.get("TRTMC_BINARY", str(runtime / "trtmc"))
    assert resolve_family(load_model_metadata(root))[0] == MANIFEST["family"]
    assert (runtime / "libtrtmc_model_bros.so").is_file()
    requests = fixtures(root)
    record_evidence("inputs", dict(manifest=manifest, case=case, requests=requests))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=MANIFEST["hf_id"] if revision else None,
             hf_revision=revision, revision_verified=revision is not None,
             provenance="hub_snapshot" if revision else "unverified_local_override"),
    )
    with evidence_stage("reference"):
        expected = reference(root, requests, tmp_path)
    record_evidence("reference", expected)
    assert expected[0] == expected[-1]
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                manifest["family"],
                manifest["task"],
                manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                quantization=manifest.get("quantization"),
            )
        )
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(native_build / "test_bros_sdk_cpp"), str(bundle), str(runtime), str(path)]
        native_env = os.environ.copy()
        native_env["LD_LIBRARY_PATH"] = os.pathsep.join(
            part for part in (str(runtime), native_env.get("LD_LIBRARY_PATH")) if part
        )
        libraries = ("libtrtmc_c.so.1", "libtrtmc_runtime.so", "libtrtmc_core.so")
        linkage = subprocess.run(
            ["ldd", command[0]], check=True, capture_output=True, text=True, env=native_env, timeout=30
        ).stdout
        loaded = {}
        for line in linkage.splitlines():
            name, separator, target = line.strip().partition(" => ")
            if separator and name in libraries:
                loaded[name] = Path(target.rsplit(" (", 1)[0]).resolve()
        for name in libraries:
            expected_library = runtime / name
            assert expected_library.is_file() and loaded.get(name) == expected_library.resolve(), (
                name, loaded.get(name), expected_library
            )
        record_evidence("native_libraries", {name: str(path) for name, path in loaded.items()})
        completed = subprocess.run(
            command, check=True, text=True, capture_output=True, env=native_env, timeout=300
        )
        actual = json.loads(completed.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    assert len(actual) == len(expected) and actual[0] == actual[-1]
    comparisons = [_compare(case, observed, wanted) for observed, wanted in zip(actual, expected)]
    if comparisons[0] is not None:
        record_evidence("comparison", dict(errors=comparisons, bounds=case))
    path = tmp_path / "document.json"
    path.write_text(json.dumps(requests[0]))
    with evidence_stage("cli"):
        command = [
            binary,
            "encode-document",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--input",
            str(path),
        ]
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        observed = json.loads(completed.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
        assert observed["dim"] == 768
        _compare(case, observed, expected[0])
    record_evidence("native", actual)
