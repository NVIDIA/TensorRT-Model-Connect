# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native SDK tasks with an offline PyTorch reference."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tools.e2e_evidence import evidence_stage, record_evidence


FAMILY = "pp_ocrv5_mobile_rec"
TEST_ROOT = Path(__file__).resolve().parent
MANIFESTS = {
    data["name"]: data
    for path in sorted((TEST_ROOT / "manifests").glob("*.json"))
    for data in [json.loads(path.read_text(encoding="utf-8"))]
}
CASES = {
    case["name"]: (name, case)
    for name, manifest in MANIFESTS.items()
    for case in manifest["testcases"]
}


def _options(config, key):
    return {
        value.strip()
        for argument in config.getoption(key) or []
        for value in argument.split(",")
        if value.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _options(config, "--e2e-model")
    if models_file := config.getoption("--e2e-models-file"):
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    requested = _options(config, "--e2e-testcase")
    own_only = all(
        Path(argument.split("::", 1)[0]).resolve().is_relative_to(TEST_ROOT)
        for argument in config.args
    )
    selected = _selected_cases(models, requested, own_only=own_only)
    if not models and not requested:
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="explicit E2E selection required"))
            for name in selected
        ]
    metafunc.parametrize("case_name", selected)


def _selected_cases(models, requested, *, own_only=False):
    own_models = {FAMILY, *MANIFESTS, *CASES}
    selected = [
        name
        for name, (manifest, _) in CASES.items()
        if (not models or models.intersection((FAMILY, manifest, name)))
        and (not requested or name in requested)
    ]
    if models.intersection(own_models) and not selected:
        raise pytest.UsageError(f"explicit selectors match no case for {FAMILY}")
    unknown = requested.difference(CASES)
    if not own_only and (not models or not models.issubset(own_models)):
        unknown = {name for name in unknown if name.startswith("latin-pp-ocrv5-mobile-")}
    if unknown:
        raise pytest.UsageError(f"unknown {FAMILY} cases: {sorted(unknown)}")
    return selected


def _required_path(label):
    value = os.environ.get(label)
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value).resolve()
    assert path.exists(), f"{label} does not exist: {path}"
    return path


@pytest.fixture(scope="module")
def reference():
    from huggingface_hub import snapshot_download
    import torch

    from .reference.recognize import Reference

    manifest = next(iter(MANIFESTS.values()))
    checkpoint = Path(
        snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )
    torch.set_num_threads(2)
    return checkpoint, Reference(checkpoint)


@pytest.fixture(scope="module")
def bundles(tmp_path_factory, reference):
    # Build only the task selected by each case, once per session.
    checkpoint, _ = reference
    return checkpoint, tmp_path_factory.mktemp("pp-ocrv5-bundles"), {}


def _bundle(manifest_name, bundles):
    from tensorrt_model_connect import BuildRequest, build

    checkpoint, folder, cache = bundles
    if manifest_name not in cache:
        manifest = MANIFESTS[manifest_name]
        path = folder / manifest["bundle"]
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=path,
                family=FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )
        cache[manifest_name] = path
    return cache[manifest_name]


def _run_json(bundle, image, task):
    binary = _required_path("TRTMC_BINARY")
    runtime = _required_path("TRTMC_RUNTIME_ROOT")
    assert (runtime / f"libtrtmc_model_{FAMILY}.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    if task == "images_text_to_text":
        command, options = "run", ["--prompt", ""]
    else:
        command, options = "extract-features", ["--task", task]
    result = subprocess.run(
        [
            str(binary),
            command,
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--image",
            str(image),
            *options,
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    payloads = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(payloads) == 1, result.stdout[-1500:]
    return payloads[0]


def _compare_features(native, features, content_width, tmp_path):
    limit = min((content_width + 7) // 8, features.shape[-1])
    reference = features[0, :, 0, :limit].T.contiguous().numpy()
    actual = np.asarray(native["last_hidden_state"], dtype=np.float32).reshape(reference.shape)
    assert native["last_hidden_state_shape"] == [1, limit, 480]
    assert native["grid_shape"] == [1, limit]
    assert len(native["tokens"]) == limit
    for index, token in enumerate(native["tokens"]):
        assert (token["role"], token["grid_row"], token["grid_column"]) == ("patch", 0, index)
        assert token["source_normalized_box"] == pytest.approx(
            [index * 8 / content_width, 0, min(content_width, (index + 1) * 8) / content_width, 1]
        )
    # On the balance fixture, GB300/TensorRT 11.5 FP32 gives 1.82e-6 (one image).
    # A BGR channel-swap control on that image gives 0.0192.
    error = float(np.linalg.norm(actual - reference) / np.linalg.norm(reference))
    check = {
        "name": "relative_l2",
        "label": "Relative L2",
        "scope": "independent_reference",
        "actual": error,
        "operator": "<=",
        "expected": 0.001,
        "passed": error <= 0.001,
    }
    native_path, reference_path = tmp_path / "native.npy", tmp_path / "reference.npy"
    np.save(native_path, actual)
    np.save(reference_path, reference)
    record_evidence("native", {"features": native_path})
    record_evidence("reference", {"features": reference_path, "mode": "pytorch"})
    record_evidence(
        "reference_comparison",
        {
            "label": "Backbone feature map",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [check],
        },
    )
    assert np.isfinite(actual).all()
    assert error <= 0.001, f"relative L2 {error:.6g}"


def test_official_checkpoint_e2e(case_name, reference, bundles, tmp_path):
    from PIL import Image
    import torch

    from .reference.recognize import processor

    manifest_name, case = CASES[case_name]
    manifest = MANIFESTS[manifest_name]
    task = manifest["task"]
    image = TEST_ROOT / case["test_image"]
    record_evidence(
        "checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]}
    )
    record_evidence("inputs", {"image": image})
    with evidence_stage("build"):
        bundle = _bundle(manifest_name, bundles)
    _, oracle = reference
    with evidence_stage("reference"), torch.inference_mode(), Image.open(image) as source:
        pixels, content_width = processor(source)
        features = oracle.features(pixels)
        if task == "images_text_to_text":
            reference_text, reference_ids = oracle.decode(oracle.logits(features))
    with evidence_stage("native"):
        native = _run_json(bundle, image, task)
    with evidence_stage("compare"):
        if task == "image_to_token_features":
            _compare_features(native, features, content_width, tmp_path)
        else:
            _compare_text(native, reference_text, reference_ids, case["expected_text"], tmp_path)


def _compare_text(native, reference_text, reference_ids, expected_text, tmp_path):
    native_ids = native["token_ids"]
    native_path, reference_path = tmp_path / "native-ids.npy", tmp_path / "reference-ids.npy"
    np.save(native_path, np.asarray(native_ids, dtype=np.int32))
    np.save(reference_path, np.asarray(reference_ids, dtype=np.int32))
    record_evidence("native", {"text": native["text"], "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    checks = [
        ("ctc_ids", "Exact CTC class IDs", native_ids == reference_ids),
        ("line_text", "Exact line text", native["text"] == reference_text == expected_text),
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "Text recognition",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": int(passed),
                    "operator": "==",
                    "expected": 1,
                    "passed": passed,
                }
                for name, label, passed in checks
            ],
        },
    )
    assert native_ids == reference_ids
    assert native["text"] == reference_text == expected_text
