# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evidence persistence with deterministic consumer doubles, not model qualification."""

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from tools import e2e_evidence
from . import test_e2e as owning


@pytest.fixture
def evidence_case(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    tokenizer = Tokenizer(models.WordLevel({f"t{i}": i for i in range(300)}, unk_token="t0"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(checkpoint / "tokenizer.json"))
    (checkpoint / "generation_config.json").write_text('{"eos_token_id":299}')
    bundle = tmp_path / "fixture.bundle"
    bundle.write_bytes(b"evidence fixture, not a model bundle")
    for name, path in {
        "TRTMC_BINARY": tmp_path / "trtmc",
        "TRTMC_RUNTIME_ROOT": tmp_path,
        "TRTMC_NATIVE_BUILD_DIR": tmp_path,
    }.items():
        if path != tmp_path:
            path.touch()
        monkeypatch.setenv(name, str(path))
    monkeypatch.delenv("TRTMC_MINIMAX_M3_BUNDLE", raising=False)
    layers = {layer: np.arange(96, dtype=np.float32).reshape(3, 32) + 1 for layer in (0, 59)}

    def logits(step=0):
        values = np.ones(128, dtype=np.float32)
        values[7 + step] = 10
        return values

    class Reference:
        def __init__(self, *args, **kwargs):
            pass

        def logits(self, ids, *args):
            return logits(len(ids) - 5), layers

    monkeypatch.setattr(owning, "Reference", Reference)
    real_run = subprocess.run
    fixture = SimpleNamespace(
        checkpoint=checkpoint,
        bundle=bundle,
        failure=None,
        case=None,
        directory=tmp_path / "case",
        logits=logits,
        layers=layers,
        calls=[],
    )
    fixture.directory.mkdir()

    def run(arguments, **kwargs):
        args = [str(x) for x in arguments]
        name = Path(args[0]).name
        fixture.calls.append(args)
        if name == "test_minimax_m3_tokenizer":
            inputs = json.loads(Path(args[2]).read_text())
            rows = []
            for value in inputs:
                ids = value if isinstance(value, list) else tokenizer.encode(value).ids
                rows.append(
                    {"ids": ids, "decoded": tokenizer.decode(ids, skip_special_tokens=True)}
                )
            return subprocess.CompletedProcess(args, 0, json.dumps(rows), "")
        if name == "test_minimax_m3_logits":
            output = Path(args[4])
            output.mkdir()
            for layer, values in layers.items():
                actual = values + 10 if fixture.failure == "compare" else values
                actual.tofile(output / f"layer-{layer}.f32")
            logits().tofile(output / "logits.f32")
            return subprocess.CompletedProcess(args, 0)
        if name in {"trtmc", "test_minimax_m3_sdk_c", "test_minimax_m3_sdk_cpp"}:
            if fixture.failure == "cli" and name == "trtmc":
                raise subprocess.CalledProcessError(
                    1, args, output="partial stdout", stderr="consumer failed"
                )
            ids = list(range(7, 7 + fixture.case["max_new_tokens"]))
            text = tokenizer.decode(ids)
            payload = (
                {"token_ids": ids, "text": text}
                if name == "trtmc"
                else {"token_ids": ids, "text_hex": text.encode().hex()}
            )
            count = 2 if name.endswith("sdk_cpp") else 1
            return subprocess.CompletedProcess(
                args, 0, "\n".join(json.dumps(payload) for _ in range(count)), ""
            )
        return real_run(arguments, **kwargs)

    monkeypatch.setattr(owning.subprocess, "run", run)

    def execute(index=0):
        fixture.case = owning.MANIFEST["testcases"][index]

        def getfixturevalue(name):
            assert name == "checkpoint_bundle"
            if fixture.failure == "build":
                raise RuntimeError("engine build failed")
            return checkpoint, bundle

        config = SimpleNamespace(
            getoption=lambda name: [fixture.case["name"]] if name == "--e2e-testcase" else None
        )
        request = SimpleNamespace(config=config, getfixturevalue=getfixturevalue)
        recorder = e2e_evidence.Evidence(
            tmp_path / "retained",
            family="minimax_m3",
            case=fixture.case["name"],
            source_revision="a" * 40,
            roots=(fixture.directory,),
        )
        fixture.recorder = recorder
        token = e2e_evidence._ACTIVE.set(recorder)
        try:
            owning.test_full_checkpoint_native_continuation_e2e(
                request, fixture.directory, fixture.case["name"]
            )
        except Exception as error:
            recorder.finish("failed", failure=str(error))
            raise
        else:
            recorder.finish("passed")
        finally:
            e2e_evidence._ACTIVE.reset(token)
        return json.loads((recorder.directory / "evidence.json").read_text())

    fixture.execute = execute
    return fixture


@pytest.mark.parametrize("index", [0, 1])
def test_case_evidence_retains_outputs_and_tensors(evidence_case, monkeypatch, index):
    fixture = evidence_case
    if index:
        monkeypatch.setenv("TRTMC_MINIMAX_M3_BUNDLE", str(fixture.bundle))
    data = fixture.execute(index)
    root = fixture.recorder.directory
    retained = {entry["label"]: root / entry["path"] for entry in data["artifacts"]}
    parity = json.loads(retained["parity.json"].read_text())
    expected_ids = list(range(7, 7 + fixture.case["max_new_tokens"]))
    assert data["status"] == "passed" and data["issues"] == []
    assert data["reference"]["token_ids"] == expected_ids
    assert data["native"]["token_ids"] == expected_ids
    assert parity["outputs"]["cli"]["text"] == data["reference"]["text"]
    assert len(parity["outputs"]["cpp"]) == 2
    assert parity["logits"]["relative_l2"] == 0
    np.testing.assert_array_equal(np.load(retained["reference-logits.npy"]), fixture.logits())
    np.testing.assert_array_equal(np.fromfile(retained["logits.f32"], np.float32), fixture.logits())
    for layer, values in fixture.layers.items():
        np.testing.assert_array_equal(np.load(retained[f"reference-layer-{layer}.npy"]), values)
        np.testing.assert_array_equal(
            np.fromfile(retained[f"layer-{layer}.f32"], np.float32).reshape(values.shape), values
        )
    if index:
        np.testing.assert_array_equal(
            np.load(retained["reference-logits-step-1.npy"]), fixture.logits(1)
        )
    assert data["build"]["origin"] == ("prebuilt" if index else "module_fixture")
    assert data["thresholds"] == {
        "relative_l2": 1e-2,
        "cosine": 0.9999,
        "token_ids": "exact",
        "text": "exact",
    }
    assert {row["stage"] for row in data["timing"]} >= {
        "build",
        "reference",
        "native",
        "compare",
        "cli",
        "sdk_c",
        "sdk_cpp",
    }
    assert all(row["status"] == "passed" for row in data["timing"])
    assert not any("bundle" in entry["label"] for entry in data["artifacts"])
    assert "t7" in (root / "report.html").read_text()
    # Reports must retain copied outputs after pytest's original files disappear.
    (fixture.directory / "parity.json").unlink()
    assert json.loads(retained["parity.json"].read_text())["token_ids"] == expected_ids


@pytest.mark.parametrize("failure", ["build", "compare", "cli"])
def test_failed_case_retains_evidence_without_claiming_success(evidence_case, failure):
    fixture = evidence_case
    fixture.failure = failure
    error = {
        "build": RuntimeError,
        "compare": AssertionError,
        "cli": subprocess.CalledProcessError,
    }[failure]
    with pytest.raises(error):
        fixture.execute()
    recorder = fixture.recorder
    data = json.loads((recorder.directory / "evidence.json").read_text())
    assert data["status"] == "failed" and data["failure_stage"] == failure
    assert data["inputs"]["manifest"]["hf_revision"] == owning.MANIFEST["hf_revision"]
    assert data["timing"][-1]["status"] == "failed"
    if failure == "build":
        assert "build" not in data and "native" not in data
        assert data["artifacts"] == []
    else:
        labels = {row["label"] for row in data["artifacts"]}
        assert {"reference-logits.npy", "logits.f32", "layer-0.f32"} <= labels
        assert "parity.json" not in labels
        if failure == "compare":
            assert data["comparison"]["relative_l2"] > data["thresholds"]["relative_l2"]
        else:
            assert data["subprocess_failure"]["stderr"] == "consumer failed"
