# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare all native C-RADIO feature bindings to the official checkpoint."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family, resolve_model
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant


MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
    )
}
CASES = {
    case["name"]: (name, case)
    for name, manifest in MANIFESTS.items()
    for case in manifest["testcases"]
}
FAMILY = "radio"
# Gates of the fp32 engine; an fp16 or FP8 case states its own in the manifest testcase.
MIN_COSINE = 0.9999
MAX_RELATIVE_L2 = 0.005


def _values(config, option):
    return {
        part.strip()
        for value in config.getoption(option) or []
        for part in str(value).split(",")
        if part.strip()
    }


def _variant(manifest):
    return manifest["precision"], manifest.get("quantization") or "none"


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    selected_models = _values(config, "--e2e-model")
    selected_cases = _values(config, "--e2e-testcase")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        selected_models.update(
            name
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if (name := line.strip()) and not name.startswith("#")
        )
    if not (selected_models or selected_cases):
        skip = pytest.mark.skip(reason="select an explicit E2E case")
        metafunc.parametrize("case_name", [pytest.param(None, marks=skip)])
        return

    def selected(case):
        source = CASES[case][0]
        return (not selected_models or {FAMILY, source, case} & selected_models) and (
            not selected_cases or case in selected_cases
        )

    matched = [case for case in CASES if selected(case)]
    owned = {FAMILY, *MANIFESTS, *CASES}
    if not matched and owned & selected_models:
        raise pytest.UsageError("C-RADIO selection matches none of its testcases")
    # Each E2E test covers the cases of the manifests of its variant.
    variant = getattr(metafunc.function, "trtmc_variant", None)
    cases = [case for case in matched if _variant(MANIFESTS[CASES[case][0]]) == variant]
    if matched and not cases:
        skip = pytest.mark.skip(reason="no selected case of this variant")
        cases = [pytest.param(None, marks=skip)]
    metafunc.parametrize("case_name", cases)


def _required_path(value, label):
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _image(path: Path) -> np.ndarray:
    from PIL import Image, ImageDraw

    size = 432
    canvas = Image.new("RGB", (size, size), (222, 234, 244))
    draw = ImageDraw.Draw(canvas)
    draw.ellipse((42, 52, 158, 168), fill=(255, 186, 54))
    draw.polygon(
        [(0, 321), (144, 170), (286, 321), (340, 212), (432, 290), (432, 432), (0, 432)],
        fill=(50, 87, 95),
    )
    draw.polygon([(85, 432), (289, 432), (249, 299), (189, 310)], fill=(56, 140, 185))
    draw.rectangle((330, 314, 380, 365), fill=(175, 60, 43))
    canvas.save(path)
    return np.asarray(canvas, dtype=np.float32) / np.float32(255)


def _reference(model_dir: Path, pixels: np.ndarray):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    threads = torch.get_num_threads()
    torch.set_num_threads(min(8, threads))
    try:
        # The released class predates Transformers 5's tied-weight bookkeeping.
        # Construct the official module and strictly load its published tensors.
        config = AutoConfig.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=True
        )
        reference_class = get_class_from_dynamic_module(
            config.auto_map["AutoModel"], str(model_dir), local_files_only=True
        )
        model = reference_class(config)
        model.load_state_dict(load_file(model_dir / "model.safetensors"), strict=True)
        model.eval()
        values = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0)
        with torch.inference_mode():
            summary, patches = model(values)
        return patches[0].numpy(), summary[0].numpy()
    finally:
        torch.set_num_threads(threads)


def _run_json(binary: Path, runtime_root: Path, bundle: Path, task: str, image_path: Path):
    completed = subprocess.run(
        [
            str(binary),
            "extract-features",
            str(bundle),
            "--runtime-root",
            str(runtime_root),
            "--task",
            task,
            "--image",
            str(image_path),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def _describe(patches, summary):
    return (
        f"{patches.shape[0]} patch tokens × {patches.shape[1]} channels. "
        f"First patch, first eight channels: {patches[0, :8].tolist()}. "
        f"{summary.size} summary channels. First eight: {summary[:8].tolist()}."
    )


def _metrics(native, reference):
    assert native.shape == reference.shape
    assert np.isfinite(native).all() and np.isfinite(reference).all()
    native = native.reshape(-1).astype(np.float64)
    reference = reference.reshape(-1).astype(np.float64)
    native_norm = np.linalg.norm(native)
    reference_norm = np.linalg.norm(reference)
    assert min(native_norm, reference_norm) > 0
    return (
        float(np.dot(native, reference) / (native_norm * reference_norm)),
        float(np.linalg.norm(native - reference) / reference_norm),
    )


def _verify_sdk_consumers(
    build_dir, runtime_root, bundle, pixels, paired, native_patches, native_summary, tmp_path
):
    raw_path = tmp_path / "input_rgb.f32"
    pixels.tofile(raw_path)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    for target in ("test_radio_sdk_c", "test_radio_sdk_cpp"):
        executable = _required_path(str(build_dir / target), target)
        tokens_path = tmp_path / f"{target}_patches.f32"
        completed = subprocess.run(
            [
                str(executable),
                str(bundle),
                str(runtime_root),
                str(raw_path),
                "432",
                "432",
                str(tokens_path),
            ],
            capture_output=True,
            text=True,
            timeout=300,
            env=env,
            check=False,
        )
        assert completed.returncode == 0, f"{target}: {completed.stderr}"
        payload = json.loads(completed.stdout)
        assert (payload["rows"], payload["columns"]) == native_patches.shape
        assert (payload["grid_rows"], payload["grid_columns"]) == (27, 27)
        assert payload["pooling"] == "cls"
        assert payload["normalization"] == "none"
        sdk_patches = np.fromfile(tokens_path, dtype=np.float32).reshape(native_patches.shape)
        np.testing.assert_allclose(sdk_patches, native_patches, atol=1e-5, rtol=1e-6)
        np.testing.assert_allclose(payload["pooled"], native_summary, atol=1e-5, rtol=1e-6)
        sdk_tokens = payload["tokens"]
        assert [token["role"] for token in sdk_tokens] == [1] * len(paired["tokens"])
        assert _grid_indices(sdk_tokens) == _grid_indices(paired["tokens"])
        np.testing.assert_allclose(
            [token["box"] for token in sdk_tokens],
            [token["source_normalized_box"] for token in paired["tokens"]],
            atol=1e-6,
            rtol=0,
        )


def _grid_indices(tokens):
    return [(token["grid_row"], token["grid_column"]) for token in tokens]


@covers_variant(precision="fp32")
@pytest.mark.gpu
def test_radio_e2e(case_name, tmp_path):
    _check_case(case_name, tmp_path)


@covers_variant(precision="fp16")
@pytest.mark.gpu
def test_radio_fp16_e2e(case_name, tmp_path):
    _check_case(case_name, tmp_path)


@covers_variant(precision="fp16", quantization="fp8")
@pytest.mark.gpu
def test_radio_fp8_e2e(case_name, tmp_path):
    _check_case(case_name, tmp_path)


def _check_case(case_name, tmp_path):
    source, case = CASES[case_name]
    manifest = MANIFESTS[source]
    min_cosine = case.get("min_cosine", MIN_COSINE)
    max_relative_l2 = case.get("max_relative_l2", MAX_RELATIVE_L2)
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_model_radio.so").is_file()
    build_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    model_dir = resolve_model(manifest["hf_id"], manifest["hf_revision"])
    family, support = resolve_family(load_model_metadata(model_dir))
    assert family == FAMILY
    assert support.default_task == manifest["task"]

    image_path = tmp_path / "landscape.png"
    pixels = _image(image_path)
    record_evidence("inputs", {"prompt": "432 × 432 RGB landscape", "image": image_path})
    reference_patches, reference_summary = _reference(model_dir, pixels)

    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=family,
            task=manifest["task"],
            precision=manifest["precision"],
            quantization=manifest.get("quantization"),
            tensor_parallel_size=manifest["tensor_parallel_size"],
        )
    )
    paired = _run_json(binary, runtime_root, bundle, manifest["task"], image_path)
    assert paired["last_hidden_state_shape"] == [1, 729, 1280]
    assert paired["grid_shape"] == [27, 27]
    assert paired["pooling"] == "cls"
    assert paired["normalization"] == "none"
    assert len(paired["tokens"]) == 729
    assert [token["role"] for token in paired["tokens"]] == ["patch"] * 729
    grid = [divmod(index, 27) for index in range(729)]
    assert _grid_indices(paired["tokens"]) == grid
    np.testing.assert_allclose(
        [token["source_normalized_box"] for token in paired["tokens"]],
        [[col / 27, row / 27, (col + 1) / 27, (row + 1) / 27] for row, col in grid],
        atol=1e-6,
        rtol=0,
    )

    native_patches = np.asarray(paired["last_hidden_state"], dtype=np.float32).reshape(729, 1280)
    native_summary = np.asarray(paired["pooler_output"], dtype=np.float32)
    assert native_summary.shape == (3840,)
    token_only = _run_json(binary, runtime_root, bundle, "image_to_token_features", image_path)
    pooled_only = _run_json(binary, runtime_root, bundle, "image_to_pooled_features", image_path)
    assert token_only["last_hidden_state"] == paired["last_hidden_state"]
    assert token_only["tokens"] == paired["tokens"]
    assert pooled_only["pooler_output"] == paired["pooler_output"]
    _verify_sdk_consumers(
        build_dir, runtime_root, bundle, pixels, paired, native_patches, native_summary, tmp_path
    )

    for name, patches, summary in (
        ("native", native_patches, native_summary),
        ("reference", reference_patches, reference_summary),
    ):
        archive = tmp_path / f"{name}.npz"
        np.savez(archive, patch_features=patches, summary_features=summary)
        record_evidence(
            name,
            {
                "text": _describe(patches, summary),
                "patch_features": patches,
                "summary_features": summary,
                "archive": archive,
            },
        )
    for label, native, reference in (
        ("Patch features", native_patches, reference_patches),
        ("CLS summary", native_summary, reference_summary),
    ):
        cosine, relative_l2 = _metrics(native, reference)
        record_evidence(
            "reference_comparison",
            {
                "label": label,
                "scope": "independent_reference",
                "enforced": True,
                "native": tmp_path / "native.npz",
                "reference": tmp_path / "reference.npz",
                "checks": [
                    {
                        "name": "cosine",
                        "label": "Cosine similarity",
                        "scope": "independent_reference",
                        "actual": cosine,
                        "operator": ">=",
                        "expected": min_cosine,
                        "passed": cosine >= min_cosine,
                    },
                    {
                        "name": "relative_l2",
                        "label": "Relative L2 error",
                        "scope": "independent_reference",
                        "actual": relative_l2,
                        "operator": "<=",
                        "expected": max_relative_l2,
                        "passed": relative_l2 <= max_relative_l2,
                    },
                ],
            },
        )
        assert cosine >= min_cosine, f"{label}: cosine {cosine}"
        assert relative_l2 <= max_relative_l2, f"{label}: relative L2 {relative_l2}"
