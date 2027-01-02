# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline end-to-end check using the family build path and the public native Task.

FP32 cases must reproduce the FP32 Transformers tokens exactly. Other cases bound the
token edit distance to the reference by ``max_token_edit_fraction`` and check the native
SDK consumers against the bundle's own CLI tokens.
"""

import json
import os
import subprocess
from pathlib import Path

from tensorrt_model_connect import BuildRequest, build

from tools.e2e_evidence import evidence_stage, record_evidence

from .common import (
    CASES,
    FAMILY,
    Reference,
    model_dir,
    parametrize_cases,
    require_selected_case,
    required_path,
)


def pytest_generate_tests(metafunc):
    if "case_name" in metafunc.fixturenames:
        parametrize_cases(metafunc, "case_name")


def _result(command: list[str], env: dict[str, str]) -> dict:
    run = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr
    lines = [line for line in run.stdout.splitlines() if line.startswith("{")]
    assert len(lines) == 1, run.stdout
    return json.loads(lines[0])


def _edit_fraction(left: list[int], right: list[int]) -> float:
    """Levenshtein distance between two token lists over the longer length."""
    previous = list(range(len(right) + 1))
    for row, token in enumerate(left, 1):
        current = [row]
        for column, other in enumerate(right, 1):
            current.append(
                min(previous[column] + 1, current[-1] + 1, previous[column - 1] + (token != other))
            )
        previous = current
    return previous[-1] / max(len(left), len(right), 1)


def test_nougat_e2e(case_name: str | None, tmp_path: Path, request):
    import numpy as np
    from PIL import Image

    require_selected_case(request, case_name)
    _, manifest, case = CASES[case_name]
    checkpoint = model_dir(manifest["hf_id"], manifest["hf_revision"])
    binary = required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime = required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    native_build = required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        value for value in (str(runtime), env.get("LD_LIBRARY_PATH", "")) if value
    )

    image = Path(__file__).resolve().parent / case["image"]
    record_evidence("inputs", {"image": image, "prompt": ""})
    record_evidence(
        "checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]}
    )
    capacity = manifest["max_sequence_length"]
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=bundle,
                family=FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                max_sequence_length=capacity,
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )

    with evidence_stage("reference"):
        reference = Reference(checkpoint, device="cuda")
        reference_ids = reference.generate(image, capacity)
        reference_text = reference.decode(reference_ids)
        short_ids = reference.generate(image, 5)
        short_text = reference.decode(short_ids)
        assert 5 < len(reference_ids) < capacity and reference_ids[-1] == 2
        assert short_ids == reference_ids[:4] + [2]
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})

    command = [
        str(binary),
        "run",
        str(bundle),
        "--runtime-root",
        str(runtime),
        "--image",
        str(image),
        "--prompt",
        "",
    ]
    with evidence_stage("native"):
        payload = _result(command, env)
    native_ids, native_text = payload["token_ids"], payload["text"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    exact = manifest["precision"] == "fp32"
    with evidence_stage("compare"):
        if exact:
            assert native_ids == reference_ids
            assert native_text == reference_text
        else:
            distance = _edit_fraction(native_ids, reference_ids)
            record_evidence(
                "thresholds",
                {
                    "token_edit_fraction": distance,
                    "max_token_edit_fraction": case["max_token_edit_fraction"],
                },
            )
            assert native_ids[-1] == 2
            assert distance <= case["max_token_edit_fraction"], distance
        visible = " ".join(native_text.replace("**", "").split())
        assert visible == case["expected_text"]

    limited = _result(command + ["--set", "max_new_tokens=5"], env)
    if exact:
        assert (limited["token_ids"], limited["text"]) == (short_ids, short_text)
    else:
        assert limited["token_ids"] == native_ids[:4] + [2]

    raw = tmp_path / "methods-page.rgb.f32"
    with Image.open(image) as source:
        pixels = np.asarray(source.convert("RGB"), dtype=np.float32) / np.float32(255)
    pixels.tofile(raw)
    height, width, _ = pixels.shape
    for language in ("c", "cpp"):
        consumer = native_build / f"test_{FAMILY}_sdk_{language}"
        assert consumer.is_file(), f"missing native SDK consumer {consumer}"
        sdk = _result(
            [str(consumer), str(bundle), str(runtime), "0", str(raw), str(height), str(width)], env
        )
        assert sdk["task"] == manifest["task"]
        assert sdk["token_ids"] == native_ids
        assert bytes.fromhex(sdk["text_hex"]).decode("utf-8") == native_text

    refused = subprocess.run(
        command[:-1] + ["Summarize the page."], env=env, capture_output=True, text=True, timeout=60
    )
    assert refused.returncode != 0
    assert "takes no instruction" in refused.stderr + refused.stdout
