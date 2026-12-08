# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned TimeSformer checkpoint through the native video classification CLI."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

from families.timesformer.reference.adapter import fp32_cuda


HERE = Path(__file__).parent
MANIFEST = json.loads((HERE / "manifests/timesformer-base-finetuned-k400.json").read_text())
CASE = MANIFEST["testcases"][0]
FAMILY = MANIFEST["family"]


def _values(config, option):
    return {
        name.strip()
        for value in config.getoption(option)
        for name in value.split(",")
        if name.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models = _values(metafunc.config, "--e2e-model")
    if selection := metafunc.config.getoption("--e2e-models-file"):
        models.update(
            line.strip()
            for line in Path(selection).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _values(metafunc.config, "--e2e-testcase")
    name = CASE["name"]
    own_model = bool(models & {FAMILY, MANIFEST["name"], name})
    if cases and name in cases and (own_model or not models):
        parameter = pytest.param(name)
    elif cases and (own_model or not models or name in cases):
        parameter = pytest.param(None, id="unmatched")
    elif own_model:
        parameter = pytest.param(name)
    else:
        parameter = pytest.param(
            name, marks=pytest.mark.skip(reason="TimeSformer E2E not selected")
        )
    metafunc.parametrize("case_name", [parameter])


def checkpoint():
    from huggingface_hub import hf_hub_download

    paths = [
        Path(
            hf_hub_download(
                repo_id=MANIFEST["hf_id"],
                filename=filename,
                revision=MANIFEST["hf_revision"],
                local_files_only=True,
            )
        )
        for filename in ("config.json", "preprocessor_config.json", "pytorch_model.bin")
    ]
    if any(path.parent != paths[0].parent for path in paths):
        raise ValueError("TimeSformer checkpoint files resolved to different snapshots")
    return paths[0].parent


def reference(root, frames):
    import torch
    from transformers import TimesformerForVideoClassification, VideoMAEImageProcessor

    processor = VideoMAEImageProcessor.from_pretrained(root, local_files_only=True)
    model, info = TimesformerForVideoClassification.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=MANIFEST["trust_remote_code"],
        use_safetensors=False,
        dtype=torch.float32,
        output_loading_info=True,
    )
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        assert not info.get(key), (key, info[key])
    model = model.cuda().eval()
    images = []
    for path in frames:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    pixels = processor(images, return_tensors="pt").pixel_values
    assert tuple(pixels.shape) == (1, 8, 3, 224, 224)
    with fp32_cuda(), torch.inference_mode():
        logits = model(pixels.cuda()).logits[0]
        return logits.cpu().numpy(), model.config.id2label


def run_native(bundle, frames):
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    binary = os.environ.get("TRTMC_BINARY", str(runtime / "trtmc"))
    command = [binary, "classify-video", str(bundle), "--runtime-root", str(runtime)]
    for path in frames:
        command.extend(("--frame", str(path)))
    record_evidence("commands", {"argv": command})
    completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_checkpoint_e2e(case_name, request, tmp_path):
    if case_name is None:
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec")
            and "e2e" in (item.originalname or "")
            and item.get_closest_marker("skip") is None
        }
        if _values(request.config, "--e2e-testcase") & collected:
            pytest.skip("selected E2E case belongs to another family")
        pytest.fail("the selected --e2e-testcase matches no collected E2E case")

    assert CASE["reference_precision"] == "fp32"
    root = checkpoint()
    frames = [HERE / "data" / f"poi-{index:02}.png" for index in range(1, 9)]
    assert len({path.read_bytes() for path in frames}) == 8
    record_evidence("inputs", {f"Frame {i + 1}": path for i, path in enumerate(frames)})
    record_evidence(
        "checkpoint", {"hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"]}
    )
    assert resolve_family(load_model_metadata(root))[0] == FAMILY
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("reference"):
        reference_logits, labels = reference(root, frames)
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                FAMILY,
                MANIFEST["task"],
                MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    with evidence_stage("native"):
        native = run_native(bundle, frames)
        reversed_native = run_native(bundle, list(reversed(frames)))
    native_logits = np.asarray(native["logits"], dtype=np.float32)
    assert native_logits.shape == reference_logits.shape == (400,)
    assert np.isfinite(native_logits).all() and np.isfinite(reference_logits).all()
    reference_top_class = int(reference_logits.argmax())
    reference_top_score = float(1 / np.exp(reference_logits - reference_logits.max()).sum())
    error = float(np.max(np.abs(native_logits - reference_logits)))
    probability_error = abs(float(native["top_score"]) - reference_top_score)
    # One labeled clip and its reversed-order control. CPU reference deltas were
    # 0.079920 for logits and 0.000509 for confidence. Require separation on GPU.
    reversed_logits = np.asarray(reversed_native["logits"], dtype=np.float32)
    assert reversed_logits.shape == reference_logits.shape and np.isfinite(reversed_logits).all()
    reversed_error = float(np.max(np.abs(reversed_logits - reference_logits)))
    reversed_probability_error = abs(float(reversed_native["top_score"]) - reference_top_score)
    record_evidence(
        "negative_control",
        {
            "input": "The same eight files in reverse chronological order",
            "max_abs_logit_delta": reversed_error,
            "probability_delta": reversed_probability_error,
        },
    )
    outputs = (
        ("native", native_logits, native["top_class"], native["top_score"]),
        ("reference", reference_logits, reference_top_class, reference_top_score),
    )
    output_paths = {}
    for key, logits, index, score in outputs:
        output_paths[key] = tmp_path / f"{key}-logits.npy"
        np.save(output_paths[key], logits)
        record_evidence(
            key,
            {
                "logits": logits,
                "top_class": index,
                "top_score": score,
                "label": labels.get(index, "Unknown Kinetics-400 class"),
            },
        )
    check_rows = (
        (
            "logits_max_abs",
            "Maximum absolute logit error",
            error,
            "<=",
            CASE["max_logits_abs_error"],
        ),
        (
            "probability_abs",
            "Absolute probability error",
            probability_error,
            "<=",
            CASE["max_probability_abs_error"],
        ),
        ("top_class", "Top class equality", native["top_class"], "==", reference_top_class),
    )
    record_evidence(
        "reference_comparison",
        {
            "label": case_name,
            "scope": "independent_reference",
            "enforced": True,
            **output_paths,
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": value,
                    "operator": op,
                    "expected": expected,
                    "passed": value == expected if op == "==" else value <= expected,
                }
                for name, label, value, op, expected in check_rows
            ],
        },
    )
    assert native["top_class"] == int(native_logits.argmax())
    assert labels[reference_top_class] == "spinning poi"
    assert native["top_class"] == reference_top_class
    assert error <= CASE["max_logits_abs_error"]
    assert probability_error <= CASE["max_probability_abs_error"]
    assert reversed_error > CASE["max_logits_abs_error"]
    assert reversed_probability_error > CASE["max_probability_abs_error"]
