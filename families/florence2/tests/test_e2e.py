# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the bundled native caption tasks with the original checkpoint."""

import json
import os
from hashlib import file_digest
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
CHECKPOINT_HASHES = {
    "config.json": "c666d0fe0172d46e115e8fba6cd93cd83714575b33a73005cab8d24ce2a3aa8f",
    "model.safetensors": "03075d2d2d2bbd3e180b9ba0afae4aa8563226e2d32911656966e05b2f2ee060",
    "preprocessor_config.json": "2f5921bbc53c7cc04251e1027b45b1cec726276be6db23d1bb40641bfbe2cf29",
    "tokenizer.json": "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e",
    "tokenizer_config.json": "79ffcf43af8ebda99d165f61d243180da2e2639952e41e71e11611c18770489c",
    "vocab.json": "394fdc63c71aabe0a9b97117f5d62fb5fcc4d59b2b3ea929a3929e6a53217b3c",
}
SHORT_LIMIT = 5


def _sha256(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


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


def _sdk(bundle, runtime, images, tmp_path, max_new_tokens=0):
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
        run = _run([str(consumer), str(bundle), str(runtime), str(max_new_tokens), *arguments])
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
        assert len(output[language]) == len(images), f"{language} SDK result count"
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
    with evidence_stage("checkpoint"):
        hashes = {name: _sha256(checkpoint / name) for name in CHECKPOINT_HASHES}
        assert hashes == CHECKPOINT_HASHES, (
            "Florence-2 checkpoint files differ from the pinned snapshot"
        )
    record_evidence(
        "inputs",
        {
            "checkpoint": MANIFEST["hf_id"],
            "revision": MANIFEST["hf_revision"],
            "prompt": "<CAPTION>",
            "images": images,
            "checkpoint_sha256": hashes,
            "max_sequence_length": MANIFEST["max_sequence_length"],
            "short_max_new_tokens": SHORT_LIMIT,
            "expected_text": CASE["expected_text"],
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
    record_evidence("bundle", {"sha256": _sha256(bundle), "size_bytes": bundle.stat().st_size})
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
        first, second = _reference(checkpoint, images, MANIFEST["max_sequence_length"])
        limited = _reference(checkpoint, images[:1], SHORT_LIMIT)[0]
    reference = [
        {key: result[key] for key in ("token_ids", "text")} for result in (first, second, limited)
    ]
    record_evidence("reference", reference)
    with evidence_stage("native"):
        native = [_payload(_run(invoke(image))) for image in images]
        native.append(
            _payload(_run(invoke(images[0], "<CAPTION>", "--max-new-tokens", str(SHORT_LIMIT))))
        )
        sdk = _sdk(bundle, runtime, [*images, images[0]], tmp_path)
        sdk_limited = _sdk(bundle, runtime, images[:1], tmp_path, SHORT_LIMIT)
    record_evidence("actual", native)
    record_evidence("sdk", sdk)
    record_evidence("sdk limited", sdk_limited)
    with evidence_stage("compare"):
        for entry, image in zip((first, second), images, strict=True):
            assert entry["image"] == image.name
            assert entry["text"] == CASE["expected_text"][image.name]
        eos = json.loads((checkpoint / "config.json").read_text())["text_config"]["eos_token_id"]
        assert all(result["token_ids"][-1] == eos for result in reference)
        assert len(limited["token_ids"]) == SHORT_LIMIT
        assert limited["token_ids"][:-1] == first["token_ids"][: SHORT_LIMIT - 1]
        assert native == reference
        assert sdk["c"] == sdk["cpp"] == [*native[:2], native[0]]
        assert sdk_limited["c"] == sdk_limited["cpp"] == [reference[-1]]
        invalid = subprocess.run(
            invoke(images[0], "<OD>"),
            capture_output=True,
            text=True,
            timeout=60,
        )
        record_evidence(
            "unsupported prompt", {"exit_code": invalid.returncode, "detail": invalid.stderr}
        )
        assert invalid.returncode != 0 and "<CAPTION>" in invalid.stderr
