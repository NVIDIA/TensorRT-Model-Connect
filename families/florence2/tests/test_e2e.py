# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the bundled native caption tasks with the original checkpoint."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests" / "florence-2-base.json").read_text())
CASE = MANIFEST["testcases"][0]


def _run(command, **kwargs):
    result = subprocess.run(command, capture_output=True, text=True, timeout=600, **kwargs)
    assert result.returncode == 0, result.stderr[-5000:]
    return result.stdout


def _payload(stdout):
    payloads = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    assert len(payloads) == 1, stdout
    return {key: payloads[0][key] for key in ("text", "token_ids")}


def _reference(checkpoint, images, limit):
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    script = ROOT.parent / "reference" / "adapter.py"
    return json.loads(
        _run(
            [
                os.environ["TRTMC_FLORENCE2_REFERENCE_PYTHON"],
                str(script),
                str(checkpoint),
                str(limit),
                *map(str, images),
            ],
            env=env,
        )
    )


def _sdk(bundle, runtime, images, tmp_path):
    arguments = []
    for index, image in enumerate(images):
        with Image.open(image) as source:
            pixels = np.asarray(source.convert("RGB"), dtype=np.float32) / np.float32(255.0)
        raw = tmp_path / f"{index}.f32"
        pixels.tofile(raw)
        arguments.extend([str(raw), str(pixels.shape[0]), str(pixels.shape[1])])
    output = {}
    for language in ("c", "cpp"):
        consumer = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / f"test_florence2_sdk_{language}"
        run = _run([str(consumer), str(bundle), str(runtime), "0", *arguments])
        output[language] = []
        for line in run.splitlines():
            if line.startswith("{"):
                result = json.loads(line)
                assert result["task"] == "images_text_to_text"
                output[language].append(
                    {
                        "text": bytes.fromhex(result["text_hex"]).decode("utf-8"),
                        "token_ids": result["token_ids"],
                    }
                )
    return output


@pytest.mark.parametrize("case_name", [CASE["name"]])
def test_official_checkpoint_e2e(case_name, tmp_path, pytestconfig):
    selected = {
        value.strip()
        for option in ("--e2e-model", "--e2e-testcase")
        for raw in pytestconfig.getoption(option, default=[]) or []
        for value in raw.split(",")
    }
    if not selected.intersection({"florence2", case_name}):
        pytest.skip("The official Florence-2 checkpoint test requires explicit selection")
    checkpoint = Path(os.environ["TRTMC_FLORENCE2_MODEL_DIR"])
    images = [ROOT / name for name in CASE["test_images"]]
    record_evidence(
        "inputs",
        {
            "checkpoint": MANIFEST["hf_id"],
            "revision": MANIFEST["hf_revision"],
            "prompt": "<CAPTION>",
            "images": images,
        },
    )
    record_evidence("thresholds", {"token_ids": "exact", "text": "exact"})
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=bundle,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                max_sequence_length=MANIFEST["max_sequence_length"],
            )
        )
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])

    def invoke(image, prompt="<CAPTION>", *extra):
        return [
            os.environ["TRTMC_BINARY"],
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--image",
            str(image),
            "--prompt",
            prompt,
            *extra,
        ]

    with evidence_stage("reference"):
        first, second = _reference(checkpoint, images, 32)
        limited = _reference(checkpoint, images[:1], 5)[0]
    reference = [
        {key: result[key] for key in ("token_ids", "text")} for result in (first, second, limited)
    ]
    record_evidence("reference", reference)
    with evidence_stage("native"):
        native = [_payload(_run(invoke(image))) for image in images]
        native.append(_payload(_run(invoke(images[0], "<CAPTION>", "--max-new-tokens", "5"))))
        sdk = _sdk(bundle, runtime, [*images, images[0]], tmp_path)
    record_evidence("actual", native)
    record_evidence("sdk", sdk)
    with evidence_stage("compare"):
        assert all(result["text"].strip() for result in reference)
        assert reference[0]["text"] != reference[1]["text"]
        assert native == reference
        assert sdk["c"] == sdk["cpp"] == [*native[:2], native[0]]
        invalid = subprocess.run(
            invoke(images[0], "<OD>"),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert invalid.returncode != 0 and "<CAPTION>" in invalid.stderr
