# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare both SDK hidden-state axes for the pinned public checkpoint."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

from .reference import reference_states


TESTS = Path(__file__).parent
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((TESTS / "manifests").glob("*.json"))
]
# Every manifest builds the same pinned checkpoint revision.
MANIFEST = next(m for m in MANIFESTS if m["name"] == "nllb-moe-54b")
assert all(
    (m["hf_id"], m["hf_revision"]) == (MANIFEST["hf_id"], MANIFEST["hf_revision"])
    for m in MANIFESTS
)
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
FAMILY = "nllb_moe"
TASKS = frozenset({"text_encoder_decoder_hidden_states"})
# On one GB300 with TensorRT 11.5, two healthy builds on the pinned fixture
# had relative L2 at most 1.22e-6 and worst-row relative L2 at most 1.65e-6
# across the two axes. Two controls, each disabling one scaling term, gave
# matrix errors above 0.088 and worst-row errors above 0.116.
# Reduced-precision cases set their own limits in the manifest.
MAX_RELATIVE_L2 = 0.003
# FP32 Transformers states per input fixture; cases of several manifests share them.
_REFERENCES = {}


def _selected(config, case_name, items=()):
    models = set()
    for value in config.getoption("--e2e-model") or []:
        models.update(item.strip() for item in value.split(",") if item.strip())
    selected_file = config.getoption("--e2e-models-file")
    if selected_file:
        models.update(
            line.strip()
            for line in Path(selected_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = set()
    for value in config.getoption("--e2e-testcase") or []:
        cases.update(item.strip() for item in value.split(",") if item.strip())
    own_cases = set(CASES)
    if cases and not models:
        collected = {
            params["case_name"]
            for item in items
            if "e2e" in (getattr(item, "originalname", "") or "")
            and "case_name" in (params := getattr(getattr(item, "callspec", None), "params", {}))
        }
        missing = cases - (own_cases | collected)
        if missing:
            raise pytest.UsageError(f"Uncollected E2E testcases: {sorted(missing)}")
    manifest_names = {manifest["name"] for manifest in MANIFESTS}
    selected = {
        name
        for name in own_cases
        if (not models or bool(models & {FAMILY, CASES[name][0]["name"], name}))
        and (not cases or name in cases)
    }
    explicitly_selected = bool(
        models & (own_cases | manifest_names | {FAMILY}) or cases & own_cases
    )
    if explicitly_selected and not selected:
        raise pytest.UsageError("NLLB-MoE E2E selectors do not select a case from this family")
    return bool(models or cases) and case_name in selected


@pytest.fixture(scope="module")
def built_bundles(tmp_path_factory):
    """Build each manifest's bundle once; keep one at a time (each holds 54B weights)."""
    from huggingface_hub import snapshot_download

    model_dir = Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    built = {}

    def get(manifest):
        if manifest["name"] not in built:
            for old in built.values():
                old.unlink(missing_ok=True)
            built.clear()
            bundle = tmp_path_factory.mktemp("nllb-moe-bundle") / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir,
                    bundle,
                    FAMILY,
                    manifest["task"],
                    manifest["precision"],
                    quantization=manifest.get("quantization"),
                    max_sequence_length=manifest["max_sequence_length"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                )
            )
            built[manifest["name"]] = bundle
        return model_dir, built[manifest["name"]]

    yield get
    for bundle in built.values():
        bundle.unlink(missing_ok=True)


@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@pytest.mark.parametrize("case_name", list(CASES))
def test_e2e(pytestconfig, request, tmp_path, case_name):
    if not _selected(pytestconfig, case_name, request.session.items):
        pytest.skip("select NLLB-MoE with an explicit E2E selector")
    manifest, case = CASES[case_name]
    limits = case.get("thresholds", {})
    max_relative_l2 = limits.get("max_relative_l2", MAX_RELATIVE_L2)
    max_worst_row = limits.get("max_worst_row_relative_l2", MAX_RELATIVE_L2)
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    binary = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]).resolve() / "test_nllb_moe_sdk_cpp"
    assert binary.is_file(), f"Missing SDK consumer: {binary}"

    fixture = TESTS / "data" / case.get("inputs", f"{case_name}.json")
    inputs = json.loads(fixture.read_text(encoding="utf-8"))
    record_evidence("inputs", {"fixture": fixture, **inputs})
    record_evidence("checkpoint", f"{MANIFEST['hf_id']}@{MANIFEST['hf_revision']}")
    model_dir, bundle = request.getfixturevalue("built_bundles")(manifest)
    output = subprocess.run(
        [str(binary), str(bundle), str(runtime), str(fixture)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30 * 60,
    )
    native = json.loads(output.stdout)
    if fixture.name not in _REFERENCES:
        _REFERENCES[fixture.name] = reference_states(model_dir, inputs)
    arrays, width = _REFERENCES[fixture.name]
    actual_arrays = {}
    checks = []
    for axis, key in (("encoder", "source"), ("decoder", "decoder")):
        expected = arrays[axis]
        assert native[axis]["token_ids"] == inputs[key]["token_ids"]
        assert native[axis]["attention_mask"] == inputs[key]["attention_mask"]
        assert (
            native[axis]["shape"] == list(expected.shape) == [len(inputs[key]["token_ids"]), width]
        )
        actual = np.asarray(native[axis]["values"], dtype=np.float32).reshape(expected.shape)
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        actual_arrays[axis] = actual
        difference = actual.astype(np.float64) - expected
        reference = expected.astype(np.float64)
        row_norms = np.linalg.norm(reference, axis=1)
        assert np.all(row_norms > 0.0)
        metrics = {
            "relative_l2": float(np.linalg.norm(difference) / np.linalg.norm(reference)),
            "worst_row_relative_l2": float(np.max(np.linalg.norm(difference, axis=1) / row_norms)),
        }
        limit = {"relative_l2": max_relative_l2, "worst_row_relative_l2": max_worst_row}
        for metric, value in metrics.items():
            checks.append(
                {
                    "name": f"{axis}_{metric}",
                    "label": f"{axis.title()} {metric.replace('_', ' ')}",
                    "scope": "independent_reference",
                    "actual": value,
                    "operator": "<=",
                    "expected": limit[metric],
                    "passed": value <= limit[metric],
                }
            )

    native_file = tmp_path / "native.npz"
    reference_file = tmp_path / "reference.npz"
    np.savez(native_file, **actual_arrays)
    np.savez(reference_file, **arrays)
    record_evidence("native", {"file": native_file, **actual_arrays})
    record_evidence("reference", {"file": reference_file, **arrays})
    record_evidence(
        "reference_comparison",
        {
            "label": "Pinned NLLB-MoE hidden states",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_file,
            "reference": reference_file,
            "checks": checks,
        },
    )
    assert all(check["passed"] for check in checks), checks
