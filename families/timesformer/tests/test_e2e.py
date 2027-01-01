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
FAMILY = "timesformer"
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((HERE / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
assert all(manifest["family"] == FAMILY for manifest in MANIFESTS)
assert len(CASES) == sum(len(manifest["testcases"]) for manifest in MANIFESTS)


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
    selected, skipped, unmatched = [], [], False
    for name, (manifest, _) in CASES.items():
        own_model = bool(models & {FAMILY, manifest["name"], name})
        if cases and name in cases and (own_model or not models):
            selected.append(pytest.param(name, id=name))
        elif cases and (own_model or not models or name in cases):
            unmatched = True
        elif own_model:
            selected.append(pytest.param(name, id=name))
        else:
            skipped.append(
                pytest.param(
                    name, id=name, marks=pytest.mark.skip(reason="TimeSformer E2E not selected")
                )
            )
    if unmatched and not selected:
        selected.append(pytest.param(None, id="unmatched"))
    metafunc.parametrize("case_name", selected + skipped)


def checkpoint(manifest):
    from huggingface_hub import hf_hub_download

    paths = [
        Path(
            hf_hub_download(
                repo_id=manifest["hf_id"],
                filename=filename,
                revision=manifest["hf_revision"],
                local_files_only=True,
            )
        )
        for filename in ("config.json", "preprocessor_config.json", "pytorch_model.bin")
    ]
    if any(path.parent != paths[0].parent for path in paths):
        raise ValueError("TimeSformer checkpoint files resolved to different snapshots")
    return paths[0].parent


def reference(root, frames, manifest):
    import torch
    from transformers import TimesformerForVideoClassification, VideoMAEImageProcessor

    processor = VideoMAEImageProcessor.from_pretrained(root, local_files_only=True)
    model, info = TimesformerForVideoClassification.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=manifest["trust_remote_code"],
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

    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32"
    root = checkpoint(manifest)
    frames = [HERE / "data" / f"poi-{index:02}.png" for index in range(1, 9)]
    assert len({path.read_bytes() for path in frames}) == 8
    record_evidence("inputs", {f"Frame {i + 1}": path for i, path in enumerate(frames)})
    record_evidence(
        "checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]}
    )
    assert resolve_family(load_model_metadata(root))[0] == FAMILY
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("reference"):
        reference_logits, labels = reference(root, frames, manifest)
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                FAMILY,
                manifest["task"],
                manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                quantization=manifest.get("quantization"),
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
    # fp16 (B200, B300, TensorRT 11.5): logits 0.0083 to 0.0096, probability 8e-5
    # to 2.8e-4; its reversed clip 0.083 to 0.085 and 5.6e-4 to 7.9e-4, so the fp16
    # case checks the control on the logits only. fp8 (bounds 1.5, 0.05, control
    # recorded only): logits 0.39, probability 0.019; activation scales x0.3 give
    # 5.0 / 0.38 and x0.1 12.4 / 0.93 with another top class.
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
    output_paths = {}
    for key, logits, index, score in (
        ("native", native_logits, native["top_class"], native["top_score"]),
        ("reference", reference_logits, reference_top_class, reference_top_score),
    ):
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
            case["max_logits_abs_error"],
        ),
        (
            "probability_abs",
            "Absolute probability error",
            probability_error,
            "<=",
            case["max_probability_abs_error"],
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
    assert error <= case["max_logits_abs_error"]
    assert probability_error <= case["max_probability_abs_error"]
    # The reversed clip must break the bounds the case names; FP8 bounds are wider
    # than the order sensitivity of this clip, so its control is only recorded.
    controls = case.get("negative_control", ["logits", "probability"])
    if "logits" in controls:
        assert reversed_error > case["max_logits_abs_error"]
    if "probability" in controls:
        assert reversed_probability_error > case["max_probability_abs_error"]
