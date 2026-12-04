# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full pinned-checkpoint qualification, independent layer/logit oracle and public consumers."""

import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from .reference import Reference

MANIFEST = json.loads(
    (Path(__file__).parent / "manifests/minimax-m3.1-flash-bf16.json").read_text()
)


def required(name):
    value = os.environ.get(name)
    assert value, f"selected MiniMax E2E requires {name}"
    path = Path(value)
    assert path.exists(), path
    return path


def command(arguments):
    record_evidence("commands", {"argv": [str(x) for x in arguments]})
    result = subprocess.run(
        [str(x) for x in arguments], check=True, text=True, capture_output=True, timeout=7200
    )
    return [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]


def compare(actual, expected, *, name):
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    relative = float(np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-20))
    cosine = float(
        np.vdot(actual.ravel(), expected.ravel())
        / (np.linalg.norm(actual) * np.linalg.norm(expected))
    )
    metrics = dict(
        relative_l2=relative, cosine=cosine, max_abs=float(np.max(np.abs(actual - expected)))
    )
    record_evidence("comparison", {"name": name, **metrics})
    assert relative < 1e-2 and cosine > 0.9999, (relative, cosine)
    return metrics


@pytest.fixture(scope="module")
def checkpoint_bundle(tmp_path_factory):
    if os.environ.get("TRTMC_MINIMAX_M3_MODEL_DIR"):
        checkpoint = required("TRTMC_MINIMAX_M3_MODEL_DIR")
    else:
        from huggingface_hub import snapshot_download

        checkpoint = Path(
            snapshot_download(
                MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
            )
        )
    if os.environ.get("TRTMC_MINIMAX_M3_BUNDLE"):
        bundle = required("TRTMC_MINIMAX_M3_BUNDLE")
    else:
        bundle = tmp_path_factory.mktemp("minimax-m3-bundle") / MANIFEST["bundle"]
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=bundle,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    return checkpoint, bundle


@pytest.mark.e2e
@pytest.mark.gpu
@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_full_checkpoint_native_continuation_e2e(request, tmp_path, case_name):
    selected = []
    for name in ["--e2e-model", "--e2e-testcase"]:
        selected.extend(
            x.strip() for raw in (request.config.getoption(name) or []) for x in str(raw).split(",")
        )
    selection_file = request.config.getoption("--e2e-models-file")
    if selection_file:
        selected.extend(Path(selection_file).read_text().splitlines())
    if not set(selected) & {"minimax_m3", MANIFEST["name"], case_name}:
        pytest.skip("MiniMax full checkpoint E2E requires an explicit selection")
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence(
        "thresholds",
        {"relative_l2": 1e-2, "cosine": 0.9999, "token_ids": "exact", "text": "exact"},
    )
    with evidence_stage("build"):
        checkpoint, bundle = request.getfixturevalue("checkpoint_bundle")
        record_evidence(
            "build",
            {
                "bundle": str(bundle),
                "size_bytes": bundle.stat().st_size,
                "origin": "prebuilt"
                if os.environ.get("TRTMC_MINIMAX_M3_BUNDLE")
                else "module_fixture",
                "checkpoint": str(checkpoint),
            },
        )
    with evidence_stage("runtime"):
        binary = required("TRTMC_BINARY")
        runtime = required("TRTMC_RUNTIME_ROOT")
        native = required("TRTMC_NATIVE_BUILD_DIR")
        record_evidence(
            "runtime",
            {"binary": str(binary), "runtime_root": str(runtime), "native_build": str(native)},
        )
    max_new_tokens = case["max_new_tokens"]
    with evidence_stage("tokenizer"):
        tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        texts = [
            case["prompt"],
            "Hello world!",
            "HTTPServer 1234",
            "مرحبا بالعالم",
            "你好世界",
            "A café and a cafe\u0301.",
            "I'm testing\n\nthis.",
            "  trailing spaces  ",
            "<fim_prefix>hello<fim_suffix>",
        ]
        (tmp_path / "tokenizer-inputs.json").write_text(json.dumps(texts, ensure_ascii=False))
        encoded = subprocess.run(
            [
                str(native / "test_minimax_m3_tokenizer"),
                str(checkpoint / "tokenizer.json"),
                str(tmp_path / "tokenizer-inputs.json"),
            ],
            check=True,
            text=True,
            capture_output=True,
            timeout=60,
        )
        for text, actual in zip(texts, json.loads(encoded.stdout), strict=True):
            wanted = tokenizer.encode(text, add_special_tokens=False).ids
            assert actual["ids"] == wanted, (text, actual, wanted)
            assert actual["decoded"] == tokenizer.decode(wanted, skip_special_tokens=True)
        # Every single-byte token and malformed/truncated UTF-8 sequence must
        # decode like the checkpoint, including when generation stops mid-character.
        decode_ids = [[index] for index in range(256)] + [
            [0xE4, 0xBD],
            [0xE4, 0xBD, 0xA0],
            [0xE4, ord("a")],
            [0xC0, 0xAF],
            [0xED, 0xA0, 0x80],
            [0xF4, 0x90, 0x80, 0x80],
            [0, ord("a")],
        ]
        (tmp_path / "tokenizer-decode-inputs.json").write_text(json.dumps(decode_ids))
        decoded = subprocess.run(
            [
                str(native / "test_minimax_m3_tokenizer"),
                str(checkpoint / "tokenizer.json"),
                str(tmp_path / "tokenizer-decode-inputs.json"),
            ],
            check=True,
            text=True,
            capture_output=True,
            timeout=60,
        )
        for wanted, actual in zip(decode_ids, json.loads(decoded.stdout), strict=True):
            assert actual["ids"] == wanted
            assert actual["decoded"] == tokenizer.decode(wanted, skip_special_tokens=True)
        ids = tokenizer.encode(case["prompt"], add_special_tokens=False).ids
        record_evidence("inputs", {"prompt": case["prompt"], "prefix_ids": ids})
    with evidence_stage("reference"):
        reference = Reference(checkpoint, precision=MANIFEST["precision"])
        torch.set_num_threads(4)
        expected, snapshots = reference.logits(
            ids, lambda layer, _: print(f"reference layer {layer}", flush=True)
        )
        np.save(tmp_path / "reference-logits.npy", expected)
        record_evidence(
            "reference_logits", {"step": 0, "tensor": tmp_path / "reference-logits.npy"}
        )
        for layer, values in snapshots.items():
            path = tmp_path / f"reference-layer-{layer}.npy"
            np.save(path, values)
            record_evidence("reference_layer", {"layer": layer, "tensor": path})
    native_output = tmp_path / "native"
    native_command = [
        str(native / "test_minimax_m3_logits"),
        str(bundle),
        str(runtime),
        json.dumps(ids),
        str(native_output),
    ]
    record_evidence("commands", {"argv": native_command})
    with evidence_stage("native"):
        subprocess.run(native_command, check=True, timeout=7200)
        record_evidence(
            "native_tensors",
            {
                "dtype": "float32",
                "layers": {
                    str(layer): {
                        "tensor": native_output / f"layer-{layer}.f32",
                        "expected_shape": list(values.shape),
                    }
                    for layer, values in snapshots.items()
                },
                "logits": {
                    "tensor": native_output / "logits.f32",
                    "expected_shape": list(expected.shape),
                },
            },
        )
    evidence = {"prompt": case["prompt"], "prefix_ids": ids, "layers": {}}
    with evidence_stage("compare"):
        for layer, wanted in snapshots.items():
            actual = np.fromfile(native_output / f"layer-{layer}.f32", dtype=np.float32).reshape(
                wanted.shape
            )
            evidence["layers"][layer] = compare(actual, wanted, name=f"layer-{layer}")
        actual = np.fromfile(native_output / "logits.f32", dtype=np.float32)
        evidence["logits"] = compare(actual, expected, name="logits")
        assert int(actual.argmax()) == int(expected.argmax())
    with evidence_stage("reference_generation"):
        eos = json.loads((checkpoint / "generation_config.json").read_text())["eos_token_id"]
        eos = eos if isinstance(eos, list) else [eos]
        generated = []
        for step in range(max_new_tokens):
            if step:
                print(f"reference decode step {step + 1}/{max_new_tokens}", flush=True)
                expected, _ = reference.logits(ids + generated)
                assert np.isfinite(expected).all()
                np.save(tmp_path / f"reference-logits-step-{step}.npy", expected)
                record_evidence(
                    "reference_logits",
                    {"step": step, "tensor": tmp_path / f"reference-logits-step-{step}.npy"},
                )
            next_token = int(expected.argmax())
            if next_token in eos:
                break
            generated.append(next_token)
        assert len(generated) == max_new_tokens, (
            "Reference stopped before exercising every decode step"
        )
        text = tokenizer.decode(generated, skip_special_tokens=True)
        evidence.update(token_ids=generated, text=text)
        record_evidence(
            "reference", {"oracle": "family Reference", "token_ids": generated, "text": text}
        )
    config = [] if case.get("use_default_config") else [str(max_new_tokens)]
    cli_config = ["--set", f"max_new_tokens={max_new_tokens}"] if config else []
    with evidence_stage("cli"):
        cli = command(
            [
                binary,
                "run",
                bundle,
                "--runtime-root",
                runtime,
                "--task",
                MANIFEST["task"],
                "--prompt",
                case["prompt"],
                *cli_config,
            ]
        )[0]
        record_evidence("native", {"interface": "cli", **cli})
        assert cli["token_ids"] == generated and cli["text"] == text, cli
    evidence["outputs"] = {"cli": cli}
    for language in ["c", "cpp"]:
        with evidence_stage(f"sdk_{language}"):
            results = command(
                [
                    native / f"test_minimax_m3_sdk_{language}",
                    bundle,
                    runtime,
                    case["prompt"],
                    *config,
                ]
            )
            record_evidence("sdk", {"language": language, "results": results})
            evidence["outputs"][language] = results
            assert len(results) == (2 if language == "cpp" else 1)
            for result in results:
                assert result["token_ids"] == generated
                assert bytes.fromhex(result["text_hex"]).decode("utf-8") == text
            if language == "cpp":
                assert results[0] == results[1], "loaded Task changed between repeated requests"
    parity = tmp_path / "parity.json"
    parity.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
    record_evidence("parity", parity)
