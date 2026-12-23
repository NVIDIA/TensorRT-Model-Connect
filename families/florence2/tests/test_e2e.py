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
from tools.ci.environment import prepared_python
from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent
MANIFESTS = [
    json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))
]
CASES = {
    case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]
}
SHORT_LIMIT = 5


def _run(command, **kwargs):
    result = subprocess.run(command, capture_output=True, text=True, timeout=600, **kwargs)
    assert result.returncode == 0, result.stderr[-5000:]
    return result.stdout


def _payload(stdout):
    payloads = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    assert len(payloads) == 1, stdout
    return {key: payloads[0][key] for key in ("text", "token_ids")}


def _reference(manifest, checkpoint, images, limit):
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    assert manifest["reference_environment"] == "isolated"
    python = os.environ.get("TRTMC_FLORENCE2_REFERENCE_PYTHON") or prepared_python(
        ROOT.parents[2], manifest["family"], env
    )
    script = ROOT / "reference" / "adapter.py"
    return json.loads(
        _run(
            [
                str(python),
                str(script),
                str(checkpoint),
                str(limit),
                *map(str, images),
            ],
            env=env,
        )
    )


def _sdk(manifest, bundle, runtime, images, tmp_path, max_new_tokens=0):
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
                if language == "c":
                    assert result["default_max_new_tokens"] == manifest["max_sequence_length"]
                output[language].append(
                    {
                        "text": bytes.fromhex(result["text_hex"]).decode("utf-8"),
                        "token_ids": result["token_ids"],
                    }
                )
        assert len(output[language]) == len(images), f"{language} SDK result count"
    return output


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(case_name, tmp_path, pytestconfig):
    manifest, case = CASES[case_name]
    selected = {
        value.strip()
        for option in ("--e2e-model", "--e2e-testcase")
        for raw in pytestconfig.getoption(option, default=[]) or []
        for value in raw.split(",")
    }
    if not selected.intersection({manifest["family"], manifest["name"], case_name}):
        pytest.skip("The official Florence-2 checkpoint test requires explicit selection")
    from huggingface_hub import snapshot_download

    explicit = os.environ.get("TRTMC_FLORENCE2_MODEL_DIR")
    checkpoint = Path(explicit or snapshot_download(
        manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
    ))
    images = [ROOT / name for name in case["test_images"]]
    with evidence_stage("checkpoint"):
        assert checkpoint.name == manifest["hf_revision"], "Expected the pinned Florence-2 snapshot"
        assert (checkpoint / "model.safetensors").is_file()
    record_evidence(
        "inputs",
        {
            "checkpoint": manifest["hf_id"],
            "revision": manifest["hf_revision"],
            "precision": manifest["precision"],
            "prompt": "<CAPTION>",
            "images": images,
            "max_sequence_length": manifest["max_sequence_length"],
            "short_max_new_tokens": SHORT_LIMIT,
            "expected_text": case["expected_text"],
        },
    )
    record_evidence("thresholds", {"token_ids": "exact", "text": "exact"})
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=bundle,
                family=manifest["family"],
                task=manifest["task"],
                precision=manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
            )
        )
    record_evidence("bundle", {"size_bytes": bundle.stat().st_size})
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    _run([
        "cmake", "--build", os.environ["TRTMC_NATIVE_BUILD_DIR"], "--target",
        "test_florence2_sdk_c", "test_florence2_sdk_cpp",
    ])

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
        first, second = _reference(manifest, checkpoint, images, manifest["max_sequence_length"])
        limited = _reference(manifest, checkpoint, images[:1], SHORT_LIMIT)[0]
    reference = [
        {key: result[key] for key in ("token_ids", "text")} for result in (first, second, limited)
    ]
    record_evidence("reference", reference)
    with evidence_stage("native"):
        native = [_payload(_run(invoke(image))) for image in images]
        native.append(
            _payload(_run(invoke(images[0], "<CAPTION>", "--max-new-tokens", str(SHORT_LIMIT))))
        )
        sdk = _sdk(manifest, bundle, runtime, [*images, images[0]], tmp_path)
        sdk_limited = _sdk(manifest, bundle, runtime, images[:1], tmp_path, SHORT_LIMIT)
    record_evidence("native", native)
    record_evidence("sdk", sdk)
    record_evidence("sdk limited", sdk_limited)
    with evidence_stage("compare"):
        for entry, image in zip((first, second), images, strict=True):
            assert entry["image"] == image.name
            assert entry["text"] == case["expected_text"][image.name]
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
