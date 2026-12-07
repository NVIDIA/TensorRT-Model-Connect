# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native MetaCLIP 2 relevance scores with Transformers."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, record_evidence

FAMILY = "metaclip_2"
TASKS = frozenset({"text_image_to_relevance"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"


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


def _selected_cases(config) -> tuple[list[str | None], bool]:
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
    if not selected and any(selector in model_filters for selector in {FAMILY, *CASES}):
        raise pytest.UsageError(f"selected {FAMILY} has no matching E2E case")
    if not model_filters and testcase_filters and not selected:
        return ([None], True)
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


def _build(model_dir: Path, bundle: Path, manifest: dict) -> None:
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            max_sequence_length=manifest.get("max_sequence_length"),
            image_height=manifest.get("image_height"),
            image_width=manifest.get("image_width"),
            video_num_frames=manifest.get("video_num_frames"),
            max_batch_size=int(manifest.get("max_batch_size", 1)),
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
            quantization=manifest.get("quantization"),
            fp32_layers=tuple((int(layer) for layer in manifest.get("fp32_layers", ()))),
        )
    )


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


def _asset(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = TEST_ROOT / path
    assert path.is_file(), f"selected {FAMILY} E2E asset does not exist: {path}"
    return path


def _decoded_fixture(image: Path, output: Path) -> Path:
    build_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    target = "metaclip_2_decode_fixture"
    subprocess.run(["cmake", "--build", str(build_dir), "--target", target], check=True)
    subprocess.run([str(build_dir / target), str(image), str(output)], check=True)
    return output


def _reference(model_dir, image, queries):
    import torch
    from PIL import Image
    from transformers import AutoTokenizer, CLIPImageProcessor, MetaClip2Model

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    processor = CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True)
    network = MetaClip2Model.from_pretrained(model_dir, local_files_only=True).eval()
    texts = tokenizer(
        queries, padding="max_length", truncation=True, max_length=77, return_tensors="pt"
    )
    with Image.open(image) as source:
        pixels = processor(images=source.convert("RGB"), return_tensors="pt").pixel_values
    with torch.inference_mode():
        return network(pixel_values=pixels, **texts).logits_per_image[0].tolist()


def test_metaclip_2_e2e(case_name, tmp_path, request):
    config = request.config
    if not config.getoption("--e2e-model") and not config.getoption("--e2e-models-file"):
        requested = {
            case.strip()
            for raw in config.getoption("--e2e-testcase") or []
            for case in raw.split(",")
            if case.strip()
        }
        if requested:
            collected = {
                item.callspec.params.get("case_name")
                for item in request.session.items
                if hasattr(item, "callspec")
                and re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
            }
            if missing := requested - collected:
                pytest.fail(f"E2E selectors matched no collected cases: {sorted(missing)}")
    if case_name is None:
        pytest.skip("The selection belongs to another collected family")
    _, manifest, case = CASES[case_name]
    _, selection = _selected_cases(request.config)
    assert selection, "this E2E requires explicit selection"
    model_dir = _model_dir(manifest)
    binary, runtime_root = _runtime()
    bundle = tmp_path / manifest["bundle"]
    image = _asset(case["test_image"])
    queries = case["queries"]
    _build(model_dir, bundle, manifest)
    # Use the CLI's vendored decoder on both sides. The native CLI still
    # reads the original fixture, which is the file recorded in the report.
    reference_image = _decoded_fixture(image, tmp_path / "decoded-input.png")
    reference = _reference(model_dir, reference_image, queries)

    native = []
    for query in queries:
        payload = _run_json(
            binary,
            runtime_root,
            bundle,
            case,
            "rerank",
            "--task",
            manifest["task"],
            "--query",
            query,
            "--image",
            str(image),
        )
        assert payload["score_kind"] == "logit"
        native.append(float(payload["score"]))
    assert len(native) == len(reference) == len(queries) == 2
    assert native[0] > native[1]
    assert reference[0] > reference[1]

    # This bound is on logits before softmax. It preserves the checkpoint's
    # learned temperature and checks both matched and mismatched pairs.
    tolerance = 0.02
    record_evidence("inputs", {"image": image, "query": queries[0], "negative_query": queries[1]})
    record_evidence("native", {"queries": queries, "logits": native, "top_class": queries[0]})
    record_evidence("reference", {"queries": queries, "logits": reference, "top_class": queries[0]})
    record_evidence("thresholds", {"absolute_logit_error": tolerance})
    checks = []
    for query, actual, expected in zip(queries, native, reference, strict=True):
        error = abs(actual - expected)
        checks.append(
            {
                "name": query,
                "label": f"Absolute logit error for {query}",
                "scope": "independent_reference",
                "actual": error,
                "operator": "<=",
                "expected": tolerance,
                "passed": error <= tolerance,
            }
        )
    if evidence_enabled():
        native_file = tmp_path / "native.json"
        reference_file = tmp_path / "reference.json"
        native_file.write_text(
            json.dumps(dict(zip(queries, native, strict=True))), encoding="utf-8"
        )
        reference_file.write_text(
            json.dumps(dict(zip(queries, reference, strict=True))), encoding="utf-8"
        )
        record_evidence(
            "reference_comparison",
            {
                "label": "Relevance logits against Transformers",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_file,
                "reference": reference_file,
                "checks": checks,
            },
        )
    for check in checks:
        assert check["actual"] <= tolerance, check
    print(f"MetaCLIP 2 logits: native={native}, reference={reference}")
