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
    result = subprocess.run(
        [str(x) for x in arguments], check=True, text=True, capture_output=True, timeout=7200
    )
    return [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]


def compare(actual, expected):
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    relative = float(np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-20))
    cosine = float(
        np.vdot(actual.ravel(), expected.ravel())
        / (np.linalg.norm(actual) * np.linalg.norm(expected))
    )
    assert relative < 1e-2 and cosine > 0.9999, (relative, cosine)
    return dict(
        relative_l2=relative, cosine=cosine, max_abs=float(np.max(np.abs(actual - expected)))
    )


@pytest.mark.e2e
@pytest.mark.gpu
@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_full_checkpoint_native_continuation_e2e(pytestconfig, tmp_path, case_name):
    selected = []
    for name in ["--e2e-model", "--e2e-testcase"]:
        selected.extend(
            x.strip() for raw in (pytestconfig.getoption(name) or []) for x in str(raw).split(",")
        )
    selection_file = pytestconfig.getoption("--e2e-models-file")
    if selection_file:
        selected.extend(Path(selection_file).read_text().splitlines())
    names = {"minimax_m3", MANIFEST["name"]}
    names.update(case["name"] for case in MANIFEST["testcases"])
    if not set(selected) & names:
        pytest.skip("MiniMax full checkpoint E2E requires an explicit selection")
    if os.environ.get("TRTMC_MINIMAX_M3_MODEL_DIR"):
        checkpoint = required("TRTMC_MINIMAX_M3_MODEL_DIR")
    else:
        from huggingface_hub import snapshot_download

        checkpoint = Path(
            snapshot_download(
                MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
            )
        )
    binary = required("TRTMC_BINARY")
    runtime = required("TRTMC_RUNTIME_ROOT")
    native = required("TRTMC_NATIVE_BUILD_DIR")
    if os.environ.get("TRTMC_MINIMAX_M3_BUNDLE"):
        bundle = required("TRTMC_MINIMAX_M3_BUNDLE")
    else:
        bundle = tmp_path / MANIFEST["bundle"]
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
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    assert case["max_new_tokens"] == 1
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
    reference = Reference(checkpoint, precision=MANIFEST["precision"])
    torch.set_num_threads(4)
    expected, snapshots = reference.logits(
        ids, lambda layer, _: print(f"reference layer {layer}", flush=True)
    )
    np.save(tmp_path / "reference-logits.npy", expected)
    for layer, values in snapshots.items():
        np.save(tmp_path / f"reference-layer-{layer}.npy", values)
    native_output = tmp_path / "native"
    subprocess.run(
        [
            str(native / "test_minimax_m3_logits"),
            str(bundle),
            str(runtime),
            json.dumps(ids),
            str(native_output),
        ],
        check=True,
        timeout=7200,
    )
    evidence = {"prompt": case["prompt"], "prefix_ids": ids, "layers": {}}
    for layer, wanted in snapshots.items():
        actual = np.fromfile(native_output / f"layer-{layer}.f32", dtype=np.float32).reshape(
            wanted.shape
        )
        evidence["layers"][layer] = compare(actual, wanted)
    actual = np.fromfile(native_output / "logits.f32", dtype=np.float32)
    evidence["logits"] = compare(actual, expected)
    assert int(actual.argmax()) == int(expected.argmax())
    eos = json.loads((checkpoint / "generation_config.json").read_text())["eos_token_id"]
    eos = eos if isinstance(eos, list) else [eos]
    generated = [] if int(expected.argmax()) in eos else [int(expected.argmax())]
    text = tokenizer.decode(generated, skip_special_tokens=True)
    evidence.update(token_ids=generated, text=text)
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
            "--set",
            f"max_new_tokens={case['max_new_tokens']}",
        ]
    )[0]
    assert cli["token_ids"] == generated and cli["text"] == text, cli
    for language in ["c", "cpp"]:
        results = command(
            [native / f"test_minimax_m3_sdk_{language}", bundle, runtime, case["prompt"]]
        )
        assert len(results) == (2 if language == "cpp" else 1)
        for result in results:
            assert result["token_ids"] == generated
            assert bytes.fromhex(result["text_hex"]).decode("utf-8") == text
        if language == "cpp":
            assert results[0] == results[1], "loaded Task changed between repeated requests"
    (tmp_path / "parity.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
