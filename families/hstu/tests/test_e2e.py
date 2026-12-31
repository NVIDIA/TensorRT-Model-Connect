# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Selected real-checkpoint Task, cache, and alternate-profile qualification."""

import json
import os
import struct
import subprocess
from pathlib import Path
import numpy as np
import pytest
from tools.e2e_evidence import evidence_enabled, mark_loaded, record_evidence, record_reference_comparison
from tools.variant_coverage import covers_variant
from families.hstu.config import Config
from families.hstu.checkpoint import load_weights
from families.hstu.reference import Reference, example_inputs
from families.hstu.triton.native_client import NativeClient

ROOT = Path(__file__).parent
CASES = {
    case["name"]: (manifest, case)
    for path in (ROOT / "manifests").glob("*.json")
    for manifest in [json.loads(path.read_text())]
    for case in manifest["testcases"]
}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    selected = set(",".join(metafunc.config.getoption("--e2e-model")).split(",")) - {""}
    cases = set(",".join(metafunc.config.getoption("--e2e-testcase")).split(",")) - {""}
    filename = metafunc.config.getoption("--e2e-models-file")
    if filename:
        selected.update(
            value.strip()
            for value in Path(filename).read_text().splitlines()
            if value.strip() and not value.startswith("#")
        )
    names = [
        name
        for name, (m, _) in CASES.items()
        if (not selected or "hstu" in selected or m["name"] in selected or name in selected)
        and (not cases or name in cases)
    ]
    enabled = bool(selected or cases or os.environ.get("HSTU_E2E_ROOT"))
    metafunc.parametrize(
        "case_name",
        [
            name
            if enabled
            else pytest.param(name, marks=pytest.mark.skip(reason="select DLRMv3 E2E explicitly"))
            for name in sorted(names)
        ],
    )


@pytest.mark.gpu
@covers_variant(precision="fp32")
@covers_variant(precision="bf16")
def test_dlrmv3_e2e(case_name, dlrm_root, dlrm_bridge_root, tmp_path):
    manifest, case = CASES[case_name]
    root = dlrm_root
    directory = root / f"dlrmv3-{case['profile']}-{manifest['precision']}"
    runtime = os.environ["TRTMC_RUNTIME_ROOT"]
    c = Config.load(directory)
    assert manifest["family"] == "hstu"
    assert manifest["task"] == "structured_ranking"
    assert manifest["max_sequence_length"] == 512
    assert case.get("premerge", False) in (True, False)
    assert manifest["max_batch_size"] == 4
    assert manifest["tensor_parallel_size"] == manifest["context_parallel_size"] == 1
    assert case["reference_precision"] == "fp64"
    record_evidence("external_files", manifest["external_files"])
    record_evidence("artifact", dict(bundle=manifest["bundle"], checkpoint=manifest["checkpoint"]))
    # One prepared bundle per serving profile and precision, all named model.bundle. Link the
    # one this case loads under the manifest's bundle name, for tools that find a testcase's
    # bundle by that name (the run-time benchmark).
    try:
        os.link(directory / "model.bundle", tmp_path / manifest["bundle"])
    except OSError:
        pass
    record_evidence("inputs", dict(manifest=manifest, case=case, checkpoint_dir=str(directory)))
    record_evidence(
        "checkpoint", json.loads((directory / "checkpoint_provenance.json").read_text())
    )
    b = case["batch"]
    s = c.serving
    per_history = 5 * 4 * (s.history_length + 1) * 256 * 4
    maximum = c.runtime(4, manifest["precision"])["max_batch_size"]
    with NativeClient(
        directory / "model.bundle",
        runtime,
        bridge_root=dlrm_bridge_root,
        hydration=True,
        kv_cache_size_bytes=134217728,
        max_entries=8,
        lease_seconds=0,
    ) as task:
        mark_loaded()
        oracle = Reference(c, load_weights(directory, c))
        errors, agreement, overlap = [], [], []
        seeds = [*range(42, 50), *range(142, 158), *range(242, 258)]
        for seed in seeds:
            record_evidence("native", {})
            record_evidence("reference", {})
            inputs = example_inputs(c, b, seed=seed)
            record_evidence("inputs", {
                "operation": "rank candidates", "seed": seed,
                "history_lengths": inputs["history_lengths"], "num_candidates": inputs["num_candidates"],
                "first_candidate_embedding_prefix": inputs["candidate_item_embeddings"][:, 0, :8],
            })
            expected = oracle.score(inputs)
            record_evidence("reference", {"seed": seed, "mode": "FP64 checkpoint reference",
                                          "scores": expected["scores"]})
            actual = task.score(inputs)
            record_evidence("native", {"seed": seed, "scores": actual["scores"]})
            gate = json.loads((ROOT / "thresholds" / f"{case_name}.json").read_text())[
                "threshold_overrides"
            ]
            np.testing.assert_allclose(
                actual["scores"],
                expected["scores"],
                atol=gate["score_atol"],
                rtol=gate["score_rtol"],
            )
            errors.append(float(np.max(np.abs(actual["scores"] - expected["scores"]))))
            agreement.append(
                float(
                    np.mean(
                        np.argmax(actual["scores"], axis=1) == np.argmax(expected["scores"], axis=1)
                    )
                )
            )
            k = min(10, s.candidates)
            expected_top = np.argsort(-expected["scores"], axis=1, kind="stable")[:, :k]
            actual_top = np.argsort(-actual["scores"], axis=1, kind="stable")[:, :k]
            overlap.extend(
                len(set(left) & set(right)) / k for left, right in zip(expected_top, actual_top)
            )
        if evidence_enabled():
            allowance = gate["score_atol"] + gate["score_rtol"] * np.abs(expected["scores"])
            excess = float(np.max(np.abs(actual["scores"] - expected["scores"]) - allowance))
            record_reference_comparison(
                f"Ranking scores for seed {seeds[-1]}",
                {"scores": actual["scores"]}, {"scores": expected["scores"]},
                [{"name": "largest error minus the allclose allowance", "scope": "independent_reference",
                  "actual": excess, "operator": "<=", "expected": 0, "passed": excess <= 0}],
            )
        groups = []
        for begin, end in ((0, 8), (8, 24), (24, 40)):
            top1 = float(np.mean(agreement[begin:end]))
            top10 = float(np.mean(overlap[begin * b : end * b]))
            assert top1 >= gate["top1_agreement"]
            assert top10 >= gate.get("top10_overlap", 1.0)
            groups.append(
                dict(seeds=seeds[begin:end], top1=top1, top10=top10, max_abs=max(errors[begin:end]))
            )
        record_evidence("thresholds", gate)
        timestamp_errors = []
        for timestamp in (1700009984, 206587478016, 2**40):
            boundary = example_inputs(c, b, seed=42)
            boundary["query_timestamp"].fill(timestamp)
            target = oracle.score(boundary)["scores"]
            result = task.score(boundary)["scores"]
            np.testing.assert_allclose(
                result, target, atol=gate["score_atol"], rtol=gate["score_rtol"]
            )
            timestamp_errors.append(
                dict(timestamp=timestamp, max_abs=float(np.max(abs(result - target))))
            )
        record_evidence("timestamp_boundaries", timestamp_errors)
        history = {
            spec["name"]: inputs[spec["name"]] for spec in task.metadata["stages"][0]["inputs"]
        }
        request = {
            spec["name"]: inputs[spec["name"]] for spec in task.metadata["stages"][1]["inputs"]
        }
        snapshot = task.export_history(history, ["v1"] * b)
        handles = task.restore_history(snapshot)
        before = task.stats()
        restored = task.score_with_history(handles, ["v1"] * b, request)
        for key in actual:
            np.testing.assert_array_equal(actual[key], restored[key])
        after = task.stats()
        assert after["history_prepare_calls_total"] == before["history_prepare_calls_total"]
        assert after["decode_step_calls_total"] == before["decode_step_calls_total"] + 1
        assert after["resident_bytes"] == per_history * b
        assert after["reserved_bytes"] == per_history * (maximum + b)
        assert after["active_sequences"] == after["used_bytes"] == 0
        corrupt = bytearray(snapshot)
        corrupt[-1] ^= 1
        with pytest.raises(RuntimeError, match="checksum"):
            task.restore_history(bytes(corrupt))
        if s.batching == "fixed":
            with pytest.raises(RuntimeError):
                task.score(example_inputs(c, 1))
    fixture = tmp_path / "sdk-inputs.bin"
    with fixture.open("wb") as stream:
        stream.write(struct.pack("=QQQ", b, s.history_length, s.candidates))
        for spec in c.runtime(4, manifest["precision"])["inputs"]:
            stream.write(np.ascontiguousarray(inputs[spec["name"]]).tobytes())
        stream.write(np.ascontiguousarray(expected["scores"]).tobytes())
    build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    for language in ("c", "cpp"):
        subprocess.run(
            [
                str(build / f"test_hstu_sdk_{language}"),
                str(directory / "model.bundle"),
                runtime,
                str(fixture),
                str(gate["score_atol"]),
                str(gate["score_rtol"]),
            ],
            check=True,
        )
    record_evidence("sdk_consumers", {"c": "passed", "cpp": "passed"})
    record_evidence(
        "correctness",
        dict(
            case=case_name,
            max_abs_score_error=max(errors),
            top1_agreement=float(np.mean(agreement)),
            top10_overlap=float(np.mean(overlap)),
            cold_vs_restored="bit identical",
            stats=after,
            seeds=seeds,
            seed_groups=groups,
        ),
    )
