# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public relevance Task parity against the official Transformers checkpoint."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect.build import BuildRequest, build
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

FAMILY = "align"
ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "manifests/align-base.json").read_text(encoding="utf-8"))
CASE = MANIFEST["testcases"][0]
_SCORE_ATOL = 0.01


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = {
        item.strip()
        for group in config.getoption("--e2e-model") or []
        for item in group.split(",")
        if item.strip()
    }
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    names = {
        item.strip()
        for group in config.getoption("--e2e-testcase") or []
        for item in group.split(",")
        if item.strip()
    }
    name = CASE["name"]
    if models and not models.intersection({FAMILY, MANIFEST["name"], name}):
        metafunc.parametrize(
            "case_name",
            [pytest.param(name, marks=pytest.mark.skip(reason="other family selected"))],
        )
        return
    if models and names and name not in names:
        raise pytest.UsageError("ALIGN was selected but no requested testcase belongs to it")
    mark = () if models or names else pytest.mark.skip(reason="requires an explicit E2E selector")
    metafunc.parametrize("case_name", [pytest.param(name, marks=mark, id=name)])


def _check_testcase_selection(request, case_name):
    requested = {
        item.strip()
        for group in request.config.getoption("--e2e-testcase") or []
        for item in group.split(",")
        if item.strip()
    }
    if not requested:
        return
    collected = {
        item.callspec.params.get("case_name")
        for item in request.session.items
        if hasattr(item, "callspec") and item.name.startswith("test_")
    }
    missing = requested - collected
    if missing:
        pytest.fail(f"Unknown E2E testcases: {', '.join(sorted(missing))}")
    if case_name not in requested:
        pytest.skip("other family selected")


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _model_dir(manifest: dict) -> Path:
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


def _reference(model_dir, image_path, queries):
    import torch
    from PIL import Image
    from transformers import AlignModel, AlignProcessor

    model = AlignModel.from_pretrained(model_dir, local_files_only=True).eval()
    processor = AlignProcessor.from_pretrained(model_dir, local_files_only=True)
    with Image.open(image_path) as image:
        inputs = processor(
            text=list(queries), images=image.convert("RGB"), truncation=True, return_tensors="pt"
        )
    with torch.inference_mode():
        return model(**inputs).logits_per_image[0].numpy()


@pytest.mark.e2e
@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    import numpy as np

    _check_testcase_selection(request, case_name)
    assert case_name == CASE["name"]
    model_dir = _model_dir(MANIFEST)
    binary, runtime_root = _runtime()
    bundle = tmp_path / MANIFEST["bundle"]
    image = ROOT / CASE["test_image"]
    queries = (CASE["query"], CASE["negative_query"])
    record_evidence("inputs", {"image": image, "query": "\n".join(queries)})
    reference = _reference(model_dir, image, queries)

    _build(model_dir, bundle, MANIFEST)
    scores = []
    for query in queries:
        payload = _run_json(
            binary,
            runtime_root,
            bundle,
            CASE,
            "rerank",
            "--task",
            MANIFEST["task"],
            "--query",
            query,
            "--image",
            str(image),
        )
        assert payload["score_kind"] == "logit"
        scores.append(float(payload["score"]))
    native = np.asarray(scores, dtype=np.float32)
    native_top = int(native.argmax())
    reference_top = int(reference.argmax())
    error = float(np.max(np.abs(native - reference)))
    native_path = tmp_path / "native_logits.npy"
    reference_path = tmp_path / "reference_logits.npy"
    np.save(native_path, native)
    np.save(reference_path, reference)
    record_evidence("native", {"top_class": queries[native_top], "logits": native_path})
    record_evidence("reference", {"top_class": queries[reference_top], "logits": reference_path})
    record_evidence(
        "reference_comparison",
        {
            "label": "Image relevance logits and ranking",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": "max_absolute_error",
                    "label": "Maximum logit error",
                    "scope": "independent_reference",
                    "actual": error,
                    "operator": "<=",
                    "expected": _SCORE_ATOL,
                    "passed": error <= _SCORE_ATOL,
                },
                {
                    "name": "top_class",
                    "label": "Highest-scoring query index",
                    "scope": "independent_reference",
                    "actual": native_top,
                    "operator": "==",
                    "expected": reference_top,
                    "passed": native_top == reference_top,
                },
            ],
        },
    )
    assert native.shape == reference.shape == (2,)
    assert np.isfinite(native).all() and np.isfinite(reference).all()
    assert native_top == reference_top == 0
    assert error <= _SCORE_ATOL, f"ALIGN relevance error {error}: {native} vs {reference}"
