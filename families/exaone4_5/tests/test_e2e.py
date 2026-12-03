# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the public native image Task and the official EXAONE 4.5 model."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.ci.environment import prepared_python
from tools.e2e_evidence import evidence_stage, record_evidence

FAMILY = "exaone4_5"
HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "manifests/exaone-4-5-33b-bf16.json").read_text())
CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def _options(config, name):
    return {
        item.strip()
        for raw in config.getoption(name) or []
        for item in raw.split(",")
        if item.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _options(config, "--e2e-model")
    selection_file = config.getoption("--e2e-models-file")
    if selection_file:
        models.update(
            line.strip()
            for line in Path(selection_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _options(config, "--e2e-testcase")
    family_selected = bool(models & {FAMILY, MANIFEST["name"]})
    selected = [
        name
        for name in CASES
        if (not models or family_selected or name in models) and (not cases or name in cases)
    ]
    if not models and not cases:
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="explicit E2E selection required"))
            for name in selected
        ]
    elif not selected and (
        family_selected or any(name.startswith("exaone-4-5-") for name in cases | models)
    ):
        raise pytest.UsageError("EXAONE 4.5 selection matched no testcase")
    metafunc.parametrize("case_name", selected)


@pytest.fixture(scope="session")
def checkpoint():
    from huggingface_hub import snapshot_download

    repo_id, revision = MANIFEST["hf_id"], MANIFEST["hf_revision"]
    return Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            allow_patterns=["*.safetensors", "*.json", "*.jinja"],
            local_files_only=True,
        )
    )


@pytest.fixture(scope="session")
def reference_python():
    environment = MANIFEST["reference_environment"]
    if environment != "isolated":
        raise ValueError(
            f"EXAONE 4.5 requires an isolated reference environment, got {environment!r}"
        )
    return prepared_python(HERE.parents[2], FAMILY, dict(os.environ))


@pytest.fixture(scope="session")
def bundle(checkpoint, reference_python, tmp_path_factory):
    assert reference_python.is_file()
    target = tmp_path_factory.mktemp("exaone") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=target,
                family=FAMILY,
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    assert target.is_file() and target.stat().st_size > 0
    return target


def _asset(case, tmp_path):
    from PIL import Image, ImageDraw, ImageFont

    path = tmp_path / "sign.png"
    canvas = Image.new("RGB", tuple(case["size"]), "#faf9f3")
    draw = ImageDraw.Draw(canvas)
    center = (canvas.width / 2, canvas.height / 2)
    draw.rectangle((12, 12, canvas.width - 13, canvas.height - 13), outline="#243046", width=4)
    draw.text(
        center,
        case["visible_text"],
        anchor="mm",
        font=ImageFont.load_default(size=64),
        fill="#111111",
    )
    canvas.save(path)
    return path


def _run(argv, label):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, f"{label} failed: {result.stderr[-4000:]}"
    for line in reversed(result.stdout.splitlines()):
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    raise AssertionError(f"{label} did not produce JSON")


def _required_env(name):
    value = os.environ.get(name)
    assert value and Path(value).exists(), f"EXAONE 4.5 E2E requires {name}"
    return value


def test_e2e(case_name, checkpoint, bundle, reference_python, tmp_path):
    case = CASES[case_name]
    image = _asset(case, tmp_path)
    prompt = case["prompt"]
    max_new_tokens = str(case["max_new_tokens"])
    record_evidence(
        "checkpoint", {key: MANIFEST[key] for key in ("hf_id", "hf_revision", "precision")}
    )
    record_evidence(
        "inputs", {"image": image, "prompt": prompt, "visible_text": case["visible_text"]}
    )
    native_args = [
        _required_env("TRTMC_BINARY"),
        "run",
        str(bundle),
        "--runtime-root",
        _required_env("TRTMC_RUNTIME_ROOT"),
        "--image",
        str(image),
        "--prompt",
        prompt,
        "--max-new-tokens",
        max_new_tokens,
    ]
    with evidence_stage("native"):
        native = _run(native_args, "EXAONE 4.5 native")
    record_evidence("native", {"text": native["text"], "token_ids": native["token_ids"]})

    reference_args = [
        str(reference_python),
        str(HERE / "reference/exaone.py"),
        str(checkpoint),
        str(image),
        prompt,
        max_new_tokens,
    ]
    with evidence_stage("reference"):
        reference = _run(reference_args, "official Transformers EXAONE 4.5")
    record_evidence(
        "reference",
        {
            "reference_text": reference["text"],
            "reference_ids": reference["token_ids"],
            "source": "Transformers 5.14.1 EXAONE 4.5 BF16 greedy",
        },
    )

    native_ids, reference_ids = native["token_ids"], reference["token_ids"]
    native_text, reference_text = native["text"], reference["text"]
    expected = case["visible_text"].casefold()
    assert native_ids == reference_ids
    assert native_text.strip().casefold() == reference_text.strip().casefold() == expected
