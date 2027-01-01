# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, C/C++ SDK, and Transformers reference E2E for I-JEPA."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import resolve_model
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

TEST_ROOT = Path(__file__).resolve().parent
MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((TEST_ROOT / "manifests").glob("*.json"))
    )
}
# The FP32 manifest pins the checkpoint; every manifest uses the same one.
MANIFEST = MANIFESTS["ijepa-vith14-1k"]
CASE = MANIFEST["testcases"][0]
FAMILY = MANIFEST["family"]
CASES = {
    case["name"]: (manifest, case)
    for manifest in MANIFESTS.values()
    for case in manifest["testcases"]
}

# Measured on 1x NVIDIA B300 (TensorRT 11.4, FP32, TF32 disabled) against
# Transformers IJepaModel FP32 on test_img.png (256 x 1280 patch tokens + 1280-dim
# mean-pooled vector; n=3 independent healthy builds + 2 deliberate defective builds):
#   healthy FP32 (n=3, identical): token max_abs 9.763e-4, cos 1.00000000;
#                                  pooled max_abs 1.144e-5, cos 1.00000000
#   defect (tanh GELU, n=1):       token max_abs 16.36,    cos 0.98680008;
#                                  pooled max_abs 8.104e-2, cos 0.99969546
#   defect (zero pos_embed, n=1):  token max_abs 21.61,    cos 0.00239246;
#                                  pooled max_abs 4.697,    cos -0.04189044
# Max-abs bounds sit >10x above healthy FP32 noise and >80x below the tanh-GELU defect;
# MIN_COSINE=0.9999 separates healthy (1.00000000) from tanh-GELU (0.9868 token, 0.99970 pooled).
# An fp16 or quantized manifest states its own bounds in "thresholds". fp16 (TensorRT 11.5,
# test_img.png): token max_abs 1.12 / 1.83, cos 0.99980 / 0.99925; pooled max_abs 0.0124 /
# 0.0167, cos 0.999990 / 0.999988 on B200 / B300. The bounds (4.0, 0.998, 0.05, 0.9999) sit
# between those and the tanh-GELU defect above; an fp16 GELU gave token cos 0.995 on B300.
# FP8 (same image, identical on B200 and B300): token max_abs 22.3, cos 0.95234; pooled
# max_abs 0.120, cos 0.99907. Input scales x0.3: token cos 0.721, pooled max_abs 0.94, cos
# 0.957; x0.1: token cos 0.057, pooled cos 0.001. Bounds: 40.0, 0.93, 0.3, 0.998.
DEFAULT_LIMITS = {
    "token_max_abs": 1e-2,
    "pooled_max_abs": 1e-3,
    "token_cosine": 0.9999,
    "pooled_cosine": 0.9999,
}


def _limits(manifest: dict) -> dict[str, float]:
    extra = manifest.get("thresholds", {})
    unknown = set(extra) - set(DEFAULT_LIMITS)
    assert not unknown, f"unknown I-JEPA E2E thresholds: {sorted(unknown)}"
    return {**DEFAULT_LIMITS, **{key: float(value) for key, value in extra.items()}}


def _values(config, option: str) -> set[str]:
    return {
        value.strip()
        for raw in config.getoption(option) or []
        for value in str(raw).split(",")
        if value.strip()
    }


def _selected_case_names(selected_models: set[str], selected_cases: set[str]) -> list[str]:
    names = []
    for name, (manifest, _) in CASES.items():
        if selected_models and not {FAMILY, manifest["name"], name} & selected_models:
            continue
        if selected_cases and name not in selected_cases:
            continue
        names.append(name)
    if not names and selected_cases and ({FAMILY, *MANIFESTS} | CASES.keys()) & selected_models:
        raise pytest.UsageError("I-JEPA selection matches none of its testcases")
    return names


def pytest_generate_tests(metafunc) -> None:
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    selected_models = _values(config, "--e2e-model")
    selected_cases = _values(config, "--e2e-testcase")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        selected_models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _selected_case_names(selected_models, selected_cases)
    if not (selected_models or selected_cases):
        cases = [
            pytest.param(name, marks=pytest.mark.skip(reason="select an explicit E2E case"))
            for name in cases
        ]
    elif selected_cases and not selected_models and not cases:
        cases = [pytest.param(None, id="other-family-selection")]
    metafunc.parametrize("case_name", cases)


def _missing_case_names(requested: set[str], items) -> list[str]:
    collected = set()
    for item in items:
        params = getattr(getattr(item, "callspec", None), "params", {})
        name = getattr(item, "originalname", "") or ""
        if re.fullmatch(r"test_.*e2e", name) and params.get("case_name") is not None:
            collected.add(params["case_name"])
    return sorted(requested - collected)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _model_dir() -> Path:
    explicit = os.environ.get("TRTMC_IJEPA_MODEL_DIR")
    if explicit:
        return _required_path(explicit, "TRTMC_IJEPA_MODEL_DIR")
    return resolve_model(MANIFEST["hf_id"], MANIFEST["hf_revision"])


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = left.reshape(-1).astype(np.float64)
    b = right.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    assert denom > 0.0, "cosine requires non-zero feature vectors"
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


def _reference(model_dir: Path, image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    # use_fast=False matches Pillow 8-bit bilinear resampling coefficient for coefficient.
    processor = AutoImageProcessor.from_pretrained(
        str(model_dir), use_fast=False, local_files_only=True
    )
    model = AutoModel.from_pretrained(
        str(model_dir),
        dtype=torch.float32,
        local_files_only=True,
        use_safetensors=True,
    ).eval()
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(min(8, prev_threads))
    try:
        with Image.open(image_path) as image, torch.inference_mode():
            inputs = processor(images=image.convert("RGB"), return_tensors="pt")
            tokens = model(pixel_values=inputs["pixel_values"]).last_hidden_state[0].numpy()
    finally:
        torch.set_num_threads(prev_threads)
    pooled = tokens.astype(np.float64).mean(axis=0).astype(np.float32)
    return tokens.astype(np.float32), pooled


def _run_cli(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    task: str,
    image_path: Path,
) -> tuple[dict, subprocess.CompletedProcess]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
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
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    payload = json.loads(completed.stdout)
    return payload, completed


def _run_sdk_consumers(
    native_build_dir: Path,
    runtime_root: Path,
    bundle: Path,
    image_path: Path,
    expected_tokens: np.ndarray,
    expected_tokens_meta: list[dict],
    expected_pooled: np.ndarray,
    tmp_path: Path,
) -> None:
    from PIL import Image

    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / np.float32(255.0)
    height, width, _ = rgb.shape
    raw_path = tmp_path / "input_rgb.f32"
    rgb.tofile(raw_path)

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    for target in ("test_ijepa_sdk_c", "test_ijepa_sdk_cpp"):
        exe = _required_path(str(native_build_dir / target), target)
        tokens_out_path = tmp_path / f"{target}_tokens.f32"
        completed = subprocess.run(
            [
                str(exe),
                str(bundle),
                str(runtime_root),
                str(raw_path),
                str(height),
                str(width),
                str(tokens_out_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
            timeout=300,
        )
        sdk_payload = json.loads(completed.stdout)
        assert sdk_payload["rows"] == 256
        assert sdk_payload["columns"] == 1280
        assert sdk_payload["grid_rows"] == 16
        assert sdk_payload["grid_columns"] == 16
        assert sdk_payload["pooling"] == "mean"
        assert sdk_payload["normalization"] == "none"

        sdk_tokens = np.fromfile(tokens_out_path, dtype=np.float32)
        assert sdk_tokens.size == expected_tokens.size
        sdk_tokens = sdk_tokens.reshape(expected_tokens.shape)
        assert float(np.max(np.abs(sdk_tokens - expected_tokens))) <= 1e-6

        sdk_meta = sdk_payload["tokens"]
        assert len(sdk_meta) == len(expected_tokens_meta)
        for got, exp in zip(sdk_meta, expected_tokens_meta, strict=True):
            assert got["role"] == 1  # TRTMC_IMAGE_TOKEN_PATCH
            assert got["grid_row"] == exp["grid_row"]
            assert got["grid_column"] == exp["grid_column"]
            assert len(got["box"]) == 4
            for gv, ev in zip(got["box"], exp["source_normalized_box"], strict=True):
                assert math.isclose(float(gv), float(ev), abs_tol=1e-6)

        sdk_pooled = np.asarray(sdk_payload["pooled"], dtype=np.float32)
        assert sdk_pooled.shape == expected_pooled.shape
        assert float(np.max(np.abs(sdk_pooled - expected_pooled))) <= 1e-6


@pytest.mark.gpu
@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@covers_variant(precision="fp16", quantization="fp8")
def test_e2e(case_name: str | None, request, tmp_path: Path) -> None:
    requested = _values(request.config, "--e2e-testcase")
    if requested:
        missing = _missing_case_names(requested, request.session.items)
        if missing:
            pytest.fail(f"--e2e-testcase names no E2E case of this session: {', '.join(missing)}")
    if case_name is None:
        pytest.skip("the E2E selection matches a different family")
    manifest, case = CASES[case_name]
    limits = _limits(manifest)

    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    native_build_dir = _required_path(
        os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR"
    )
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()

    model_dir = _model_dir()
    image_path = _required_path(str(TEST_ROOT / case["test_image"]), "test_image")
    record_evidence("inputs", {"image": image_path})

    ref_tokens, ref_pooled = _reference(model_dir, image_path)

    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            quantization=manifest.get("quantization"),
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
        )
    )

    joint_payload, completed = _run_cli(
        binary, runtime_root, bundle, "image_to_token_and_pooled_features", image_path
    )
    record_evidence(
        "native_process",
        {"argv": completed.args, "stdout": completed.stdout[:4096], "stderr": completed.stderr},
    )

    assert joint_payload["last_hidden_state_shape"] == [1, 256, 1280]
    assert joint_payload["grid_shape"] == [16, 16]
    assert joint_payload["pooling"] == "mean"
    assert joint_payload["normalization"] == "none"

    native_tokens = np.asarray(joint_payload["last_hidden_state"], dtype=np.float32).reshape(
        256, 1280
    )
    native_pooled = np.asarray(joint_payload["pooler_output"], dtype=np.float32)
    assert native_tokens.shape == ref_tokens.shape == (256, 1280)
    assert native_pooled.shape == ref_pooled.shape == (1280,)
    assert np.isfinite(native_tokens).all() and np.isfinite(native_pooled).all()
    assert np.isfinite(ref_tokens).all() and np.isfinite(ref_pooled).all()

    # Check patch token geometry and row-major order (no CLS token).
    tokens_meta = joint_payload["tokens"]
    assert len(tokens_meta) == 256
    assert all(tok["role"] == "patch" for tok in tokens_meta)
    expected_grid = [(r, c) for r in range(16) for c in range(16)]
    actual_grid = [(int(tok["grid_row"]), int(tok["grid_column"])) for tok in tokens_meta]
    assert actual_grid == expected_grid
    for tok in tokens_meta:
        r, c = int(tok["grid_row"]), int(tok["grid_column"])
        x_min, y_min, x_max, y_max = [float(v) for v in tok["source_normalized_box"]]
        assert math.isclose(x_min, c / 16.0, abs_tol=1e-6)
        assert math.isclose(x_max, (c + 1) / 16.0, abs_tol=1e-6)
        assert math.isclose(y_min, r / 16.0, abs_tol=1e-6)
        assert math.isclose(y_max, (r + 1) / 16.0, abs_tol=1e-6)

    # Check pooled vector equals FP64 mean of patch tokens and is unnormalized.
    recomputed_pooled = native_tokens.astype(np.float64).mean(axis=0).astype(np.float32)
    assert float(np.max(np.abs(native_pooled - recomputed_pooled))) <= 1e-6
    pooled_norm = float(np.linalg.norm(native_pooled.astype(np.float64)))
    assert abs(pooled_norm - 1.0) > 1e-2

    # Check the other two bound tasks on the same bundle match exactly.
    token_only, _ = _run_cli(binary, runtime_root, bundle, "image_to_token_features", image_path)
    pooled_only, _ = _run_cli(binary, runtime_root, bundle, "image_to_pooled_features", image_path)
    token_only_arr = np.asarray(token_only["last_hidden_state"], dtype=np.float32).reshape(
        256, 1280
    )
    pooled_only_arr = np.asarray(pooled_only["pooler_output"], dtype=np.float32)
    assert np.array_equal(token_only_arr, native_tokens)
    assert np.array_equal(pooled_only_arr, native_pooled)
    assert pooled_only["pooling"] == "mean" and pooled_only["normalization"] == "none"

    # Check direct C and C++ SDK consumers match CLI tokens, metadata, and pooled output.
    _run_sdk_consumers(
        native_build_dir,
        runtime_root,
        bundle,
        image_path,
        native_tokens,
        tokens_meta,
        native_pooled,
        tmp_path,
    )

    token_max_abs = float(np.max(np.abs(native_tokens - ref_tokens)))
    token_cosine = _cosine(native_tokens, ref_tokens)
    pooled_max_abs = float(np.max(np.abs(native_pooled - ref_pooled)))
    pooled_cosine = _cosine(native_pooled, ref_pooled)

    lim = limits
    checks = [
        ("token_max_abs_error", "Token max abs error", token_max_abs, "<=", lim["token_max_abs"]),
        ("token_cosine", "Token cosine similarity", token_cosine, ">=", lim["token_cosine"]),
        ("pooled_max_abs_error", "Pooled max abs error", pooled_max_abs, "<=", lim["pooled_max_abs"]),
        ("pooled_cosine", "Pooled cosine similarity", pooled_cosine, ">=", lim["pooled_cosine"]),
    ]

    native_path = tmp_path / "native-features.npz"
    ref_path = tmp_path / "reference-features.npz"
    np.savez_compressed(native_path, last_hidden_state=native_tokens, pooler_output=native_pooled)
    np.savez_compressed(ref_path, last_hidden_state=ref_tokens, pooler_output=ref_pooled)

    record_evidence(
        "native",
        {
            "last_hidden_state": native_tokens,
            "pooler_output": native_pooled,
            "pooling": "mean",
            "normalization": "none",
            "grid_shape": [16, 16],
        },
    )
    record_evidence(
        "reference",
        {
            "last_hidden_state": ref_tokens,
            "pooler_output": ref_pooled,
            "pooling": "mean",
            "normalization": "none",
            "grid_shape": [16, 16],
        },
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Transformers IJepaModel FP32 token and mean-pooled features",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": ref_path,
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": actual,
                    "operator": op,
                    "expected": limit,
                    "passed": (actual <= limit if op == "<=" else actual >= limit),
                }
                for name, label, actual, op, limit in checks
            ],
        },
    )

    assert token_max_abs <= limits["token_max_abs"], f"token max abs {token_max_abs:.6g}"
    assert token_cosine >= limits["token_cosine"], f"token cosine {token_cosine:.8f}"
    assert pooled_max_abs <= limits["pooled_max_abs"], f"pooled max abs {pooled_max_abs:.6g}"
    assert pooled_cosine >= limits["pooled_cosine"], f"pooled cosine {pooled_cosine:.8f}"

    print(
        f"I-JEPA {manifest['name']} parity: 256x1280 tokens max_abs={token_max_abs:.6g}, "
        f"cosine={token_cosine:.8f}; pooled max_abs={pooled_max_abs:.6g}, "
        f"cosine={pooled_cosine:.8f}"
    )
