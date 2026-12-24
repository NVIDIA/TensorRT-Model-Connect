# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native DeiT logits with the pinned Transformers checkpoint."""

from __future__ import annotations

import json
import os
import operator
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "deit"
TASKS = frozenset({"image_to_class_scores"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"

# One vehicle image, 1,000 logits. The native FP32 runs differ from
# Transformers by at most 1.5e-5. Class-only inference and direct resize
# negative controls differ from the same reference by 4.66 and 1.25. A case
# may set its own bound (``max_logit_error``), as the fp16 case does.
MAX_LOGIT_ERROR = 2e-3


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            (
                line.strip()
                for line in Path(models_file).read_text(encoding="utf-8").splitlines()
                if line.strip() and (not line.lstrip().startswith("#"))
            )
        )
    testcase_filters = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    if not model_filters and (not testcase_filters):
        return (sorted(CASES), False)
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or (manifest["name"] in model_filters)
        )
        testcase_match = not testcase_filters or name in testcase_filters
        if model_match and testcase_match:
            selected.append(name)
    if not selected:
        owned_models = {FAMILY, *CASES, *(manifest["name"] for _, manifest, _ in CASES.values())}
        only_deit_paths = all(
            Path(arg.split("::", 1)[0]).resolve().is_relative_to(TEST_ROOT.parent)
            for arg in config.args
        )
        if (model_filters and model_filters <= owned_models) or (
            not model_filters and only_deit_paths
        ):
            raise pytest.UsageError("The explicit DeiT E2E selectors matched no case")
    return (sorted(selected), True)


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        names, enabled = _selected_cases(metafunc.config)
        parameters = names
        if not enabled:
            parameters = [
                pytest.param(
                    name,
                    marks=pytest.mark.skip(
                        reason="direct E2E requires one of the three explicit E2E selectors"
                    ),
                )
                for name in names
            ]
        metafunc.parametrize("case_name", parameters, ids=names)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _model_dir(manifest: dict) -> Path:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        return _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest.get("hf_revision"), local_files_only=True
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot)


def _runtime() -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= 1, f"selected {FAMILY} E2E requires one GPU"
    return (binary, runtime_root)


def _run_json(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    case: dict,
    command: str,
    *arguments: str,
) -> dict:
    invocation = [
        str(binary),
        command,
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        *arguments,
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        (value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value)
    )
    completed = subprocess.run(
        invocation,
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=int(case.get("runtime_timeout_s", 3600)),
    )
    payloads = []
    for line in completed.stdout.splitlines():
        start = line.find("{")
        if start >= 0:
            try:
                payloads.append(json.loads(line[start:]))
            except json.JSONDecodeError:
                pass
    assert payloads, f"native {command} returned no JSON: {completed.stdout[-1000:]}"
    assert all((payload == payloads[0] for payload in payloads))
    return payloads[0]


def _reference(model_dir: Path, image: Path):
    import torch
    from PIL import Image
    from transformers import DeiTForImageClassificationWithTeacher, DeiTImageProcessor

    processor = DeiTImageProcessor.from_pretrained(model_dir, local_files_only=True)
    model = DeiTForImageClassificationWithTeacher.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    with Image.open(image) as source:
        pixels = processor(images=source.convert("RGB"), return_tensors="pt")
    with torch.inference_mode():
        outputs = model(**pixels)
    logits = outputs.logits[0].numpy()
    labels = [model.config.id2label[index] for index in range(logits.size)]
    return logits, labels


def _record_reference_checks(
    tmp_path: Path, native: dict, reference: dict, max_abs_error: float, bound: float
):
    if not evidence_enabled():
        return

    native_path = tmp_path / "native-logits.npy"
    reference_path = tmp_path / "reference-logits.npy"
    np.save(native_path, native["logits"], allow_pickle=False)
    np.save(reference_path, reference["logits"], allow_pickle=False)
    compared = [
        (
            "score_shape",
            "Logit shapes match",
            int(native["logits"].shape == reference["logits"].shape),
            "==",
            1,
        ),
        (
            "label_order",
            "Class labels match",
            int(native["labels"] == reference["labels"]),
            "==",
            1,
        ),
        ("top_class", "Predicted class ID", native["top_class"], "==", reference["top_class"]),
        ("logit_error", "Maximum absolute logit error", max_abs_error, "<=", bound),
    ]
    contracts = [
        (
            "finite_native_logits",
            "Native logit values are finite",
            int(np.isfinite(native["logits"]).all()),
            "==",
            1,
        ),
        (
            "finite_reference_logits",
            "Reference logit values are finite",
            int(np.isfinite(reference["logits"]).all()),
            "==",
            1,
        ),
        ("score_kind", "Native scores are logits", int(native["score_kind"] == "logit"), "==", 1),
    ]
    operators = {"==": operator.eq, "<=": operator.le}
    record_evidence(
        "reference_comparison",
        {
            "label": "DeiT checkpoint logits",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": scope,
                    "actual": actual,
                    "operator": relation,
                    "expected": expected,
                    "passed": operators[relation](actual, expected),
                }
                for scope, rows in (("independent_reference", compared), ("contract", contracts))
                for name, label, actual, relation, expected in rows
            ],
        },
    )


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    from PIL import Image

    _, manifest, case = CASES[case_name]
    model_dir = _model_dir(manifest)
    binary, runtime_root = _runtime()
    bundle = tmp_path / manifest["bundle"]

    # Use the same lossless RGB input for the native and reference decoders.
    image = tmp_path / "vehicle.png"
    with Image.open(TEST_ROOT / case["test_image"]) as source:
        source.convert("RGB").save(image)
    record_evidence("inputs", {"image": image})

    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                quantization=manifest.get("quantization"),
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )
    with evidence_stage("native"):
        payload = _run_json(
            binary,
            runtime_root,
            bundle,
            case,
            "classify",
            "--task",
            manifest["task"],
            "--image",
            str(image),
        )
    with evidence_stage("reference"):
        reference_logits, reference_labels = _reference(model_dir, image)

    native_logits = np.asarray(payload["scores"], dtype=np.float32)
    native_labels = payload["labels"]
    with evidence_stage("compare"):
        assert native_logits.shape == reference_logits.shape
        assert np.isfinite(native_logits).all()
        assert np.isfinite(reference_logits).all()
        assert native_labels == reference_labels
        assert payload["score_kind"] == "logit"
        native_top_class = int(native_logits.argmax())
        reference_top_class = int(reference_logits.argmax())
        native = {
            "top_class": native_top_class,
            "text": f"{native_labels[native_top_class]} (class {native_top_class})",
            "labels": native_labels,
            "score_kind": payload["score_kind"],
            "logits": native_logits,
        }
        reference = {
            "top_class": reference_top_class,
            "reference_text": f"{reference_labels[reference_top_class]} (class {reference_top_class})",
            "labels": reference_labels,
            "logits": reference_logits,
        }
        record_evidence("native", native)
        record_evidence("reference", reference)
        max_abs_error = float(np.max(np.abs(native_logits - reference_logits)))
        bound = float(case.get("max_logit_error", MAX_LOGIT_ERROR))
        _record_reference_checks(tmp_path, native, reference, max_abs_error, bound)
        print(
            f"DeiT {case_name} max logit error: {max_abs_error:.3g}; "
            f"{reference_labels[reference_top_class]}"
        )
        assert max_abs_error <= bound
        assert native_top_class == reference_top_class
