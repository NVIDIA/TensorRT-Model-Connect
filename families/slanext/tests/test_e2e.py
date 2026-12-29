# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check native structure and greedy tokens against the independent checkpoint."""

import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.bundle_writer import BUNDLE_MAGIC
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).resolve().parent
MANIFESTS = [
    json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("slanext-*.json"))
]
MANIFEST = next(manifest for manifest in MANIFESTS if manifest["precision"] == "fp32")
CASES = {case["name"]: case for manifest in MANIFESTS for case in manifest["testcases"]}
CASE_MANIFESTS = {
    case["name"]: manifest for manifest in MANIFESTS for case in manifest["testcases"]
}


def _selection_decision(models, testcases, name, collected, enabled):
    identities = {MANIFEST["family"], MANIFEST["hf_id"]} | {
        manifest["name"] for manifest in MANIFESTS
    }
    unknown = testcases - collected.keys()
    if unknown:
        raise ValueError(f"Uncollected E2E testcases: {sorted(unknown)}")
    if models and testcases:
        known_models = identities | CASES.keys() | set().union(*collected.values())
        # Legacy items may omit foreign manifest aliases from their collection metadata.
        unresolved_models = models - known_models
        for case in sorted(testcases):
            owners = identities | {case} if case in CASES else collected[case]
            if not models & owners and (case in CASES or not unresolved_models):
                raise ValueError(f"E2E model selection excludes testcase: {case}")
    return bool(
        (not models or models & (identities | {name}))
        and (not testcases or name in testcases)
        and (models or testcases or enabled)
    )


def _names(values):
    return {value.strip() for entries in values for value in entries.split(",") if value.strip()}


def _case_model_names(test_path, case_name, manifest):
    names = {case_name, test_path.parent.parent.name}
    if isinstance(manifest, dict):
        for key in ("name", "hf_id"):
            value = manifest.get(key)
            if isinstance(value, str):
                names.add(value)
    return names


def _selected(request, name):
    config = request.config
    models = list(config.getoption("--e2e-model", default=[]) or [])
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.extend(
            line
            for line in Path(models_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcases = _names(config.getoption("--e2e-testcase", default=[]) or [])
    collected = {}
    for item in request.session.items if testcases else ():
        params = getattr(item, "callspec", None)
        if params is not None and (
            item.path.stem.endswith("_e2e") or item.get_closest_marker("e2e") is not None
        ):
            case_name = params.params.get("case_name")
            case = params.params.get("case")
            if not isinstance(case_name, str) and isinstance(case, dict):
                case_name = case.get("name")
            if isinstance(case_name, str):
                collected.setdefault(case_name, set()).update(
                    _case_model_names(item.path, case_name, params.params.get("manifest"))
                )
    return _selection_decision(
        _names(models), testcases, name, collected, os.environ.get("TRTMC_E2E") == "1"
    )


def _required_path(variable, *, directory=False):
    value = os.environ.get(variable)
    assert value, f"Selected E2E requires {variable}"
    path = Path(value).resolve()
    assert path.is_dir() if directory else path.is_file(), path
    return path


def _run_json(args, output):
    error_log = output.with_suffix(".stderr.log")
    try:
        with output.open("w") as stdout, error_log.open("w") as stderr:
            subprocess.run(
                [str(arg) for arg in args], check=True, stdout=stdout, stderr=stderr, timeout=120
            )
    finally:
        record_evidence(output.stem + "_logs", {"stdout": output, "stderr": error_log})
    return json.loads(output.read_text())


@pytest.fixture(scope="module")
def checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    built = {}

    def bundle(manifest):
        if manifest["name"] not in built:
            destination = tmp_path_factory.mktemp("slanext") / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=checkpoint,
                    output_path=destination,
                    family=manifest["family"],
                    task=manifest["task"],
                    precision=manifest["precision"],
                    quantization=manifest.get("quantization"),
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                )
            )
            built[manifest["name"]] = destination
        return built[manifest["name"]]

    return bundle


def _cases(precision, quantization=None):
    return sorted(
        name
        for name, manifest in CASE_MANIFESTS.items()
        if manifest["precision"] == precision and manifest.get("quantization") == quantization
    )


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@covers_variant(precision="fp32")
@pytest.mark.parametrize("case_name", _cases("fp32"))
def test_slanext_wired_e2e(case_name, tmp_path, request):
    _check_case(case_name, tmp_path, request)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@covers_variant(precision="fp16")
@pytest.mark.parametrize("case_name", _cases("fp16"))
def test_slanext_wired_fp16_e2e(case_name, tmp_path, request):
    _check_case(case_name, tmp_path, request)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@covers_variant(precision="fp16", quantization="fp8")
@pytest.mark.parametrize("case_name", _cases("fp16", "fp8"))
def test_slanext_wired_fp8_e2e(case_name, tmp_path, request):
    _check_case(case_name, tmp_path, request)


def _check_case(case_name, tmp_path, request):
    if not _selected(request, case_name):
        pytest.skip("This SLANeXt case was not selected")
    case, manifest = CASES[case_name], CASE_MANIFESTS[case_name]
    image = ROOT / case["test_image"]
    assert image.is_file()
    binary = _required_path("TRTMC_BINARY")
    runtime = _required_path("TRTMC_RUNTIME_ROOT", directory=True)
    record_evidence("inputs", {"image": image, "prompt": case["prompt"]})
    record_evidence(
        "checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]}
    )
    with evidence_stage("official_transformers"):
        reference_path = ROOT / "references" / f"{image.stem}.json"
        oracle = json.loads(reference_path.read_text())
        assert oracle["input_file"] == case["test_image"]
        assert oracle["hf_id"] == manifest["hf_id"]
        assert oracle["hf_revision"] == manifest["hf_revision"]
        # Every engine precision is checked against the FP32 Transformers reference.
        assert oracle["precision"] == "fp32"
        record_evidence("reference", oracle)
        assert oracle["transformers_version"] == "5.16.1"

    with evidence_stage("public_bundle_build"):
        native_bundle = request.getfixturevalue("bundles")(manifest)

    with evidence_stage("native_cli"):
        native_path = tmp_path / "native.json"
        actual = _run_json(
            [
                binary,
                "run",
                native_bundle,
                "--runtime-root",
                runtime,
                "--image",
                image,
                "--prompt",
                case["prompt"],
            ],
            native_path,
        )
    record_evidence("native", actual)
    actual_text, reference_text = actual["text"], oracle["text"]
    actual_ids, reference_ids = actual["token_ids"], oracle["token_ids"]
    row_count = actual_text.count("<tr>")
    cell_count = actual_text.count("</td>")
    checks = [
        ("Exact HTML structure", "independent_reference", int(actual_text == reference_text), 1),
        ("Exact greedy token IDs", "independent_reference", int(actual_ids == reference_ids), 1),
        ("Visible table rows", "contract", row_count, case["table_rows"]),
        ("Visible table cells", "contract", cell_count, case["table_cells"]),
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "Native HTML and greedy token IDs match the Transformers reference",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": label,
                    "label": label,
                    "scope": scope,
                    "actual": value,
                    "operator": "==",
                    "expected": expected,
                    "passed": value == expected,
                }
                for label, scope, value, expected in checks
            ],
        },
    )
    assert actual_text == reference_text
    assert actual_ids == reference_ids
    assert row_count == case["table_rows"]
    assert cell_count == case["table_cells"]
    if "max_feature_relative_error" in case:
        # Greedy structure tokens of these clean tables survive even badly scaled FP8
        # activations, so quantized builds also bound the encoder features.
        relative = _feature_error(native_bundle, image)
        record_evidence("encoder_features", {"relative": relative})
        assert relative <= case["max_feature_relative_error"]


def _bundle_section(path, name):
    with path.open("rb") as handle:
        assert handle.read(len(BUNDLE_MAGIC)) == BUNDLE_MAGIC
        (size,) = struct.unpack("<Q", handle.read(8))
        entry = json.loads(handle.read(size).decode())["sections"][name]
        handle.seek(len(BUNDLE_MAGIC) + 8 + size + entry["offset"])
        return handle.read(entry["length"])


def _feature_error(bundle_path, image):
    """Relative L2 error of the engine's image features against the FP32 Transformers backbone."""
    import tensorrt as trt
    import torch

    # Written by tests/reference.py:encoder_reference with Transformers 5.16.1, which the
    # test environment does not have: the resized RGB bytes of the processor and the FP32
    # backbone output for them.
    with np.load(ROOT / "references/encoder_features.npz", allow_pickle=False) as saved:
        assert str(saved["transformers_version"]) == "5.16.1"
        resized = saved[f"{image.stem}_pixels"]
        expected = saved[f"{image.stem}_features"].astype(np.float32)
    mean = np.asarray([0.485, 0.456, 0.406], np.float32)[:, None, None] * np.float32(255)
    std = np.asarray([0.229, 0.224, 0.225], np.float32)[:, None, None] * np.float32(255)
    pixels = np.zeros((1, 3, 512, 512), np.float32)
    pixels[0, :, : resized.shape[1], : resized.shape[2]] = (resized - mean) / std
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _bundle_section(bundle_path, "encoder.plan")
    )
    context = engine.create_execution_context()
    inputs = torch.from_numpy(pixels).cuda().contiguous()
    outputs = {
        name: torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
        for name in ("image_features", "attention_features")
    }
    context.set_tensor_address("pixel_values", inputs.data_ptr())
    for name, tensor in outputs.items():
        context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    actual = outputs["image_features"].cpu().numpy()
    assert np.isfinite(actual).all()
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
