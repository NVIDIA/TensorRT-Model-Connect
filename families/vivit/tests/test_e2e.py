# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned ViViT through the ordered-frame native Task and CLI."""

import gc
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = set(), set()
    for value in metafunc.config.getoption("--e2e-model"):
        models.update(value.split(","))
    file = metafunc.config.getoption("--e2e-models-file")
    if file:
        models.update(Path(file).read_text().splitlines())
    for value in metafunc.config.getoption("--e2e-testcase"):
        cases.update(value.split(","))
    selected = bool(models or cases)
    parameters = []
    for manifest, case in CASES.values():
        if models and not models.intersection({"vivit", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select VIVIT E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint(manifest):
    if path := os.environ.get("TRTMC_VIVIT_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )


def clips():
    from PIL import Image

    photo = np.asarray(
        Image.open(Path(__file__).parent / "data/test_img.jpeg").convert("RGB").resize((160, 120))
    )
    natural = [np.roll(photo, 3 * i, axis=1).copy() for i in range(32)]
    y, x = np.mgrid[:67, :101]
    moving = [
        np.stack(
            ((x * 3 + i * 7) % 256, (y * 5 - i * 9) % 256, ((x + y) * 2 + i * 11) % 256), axis=-1
        ).astype(np.uint8)
        for i in range(32)
    ]
    return [natural, moving, list(reversed(natural)), natural]


def reference(root, video, case, tmp_path, manifest):
    import torch
    from transformers import VivitForVideoClassification, VivitImageProcessor

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = VivitImageProcessor.from_pretrained(root, local_files_only=True)
    model, info = VivitForVideoClassification.from_pretrained(
        root, dtype=torch.float32, trust_remote_code=manifest["trust_remote_code"], output_loading_info=True
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    model = model.cuda().eval()
    results = []
    with torch.inference_mode():
        for i, clip in enumerate(video):
            inputs = processor(clip, return_tensors="pt")
            assert inputs.pixel_values.shape == (1, case["frames"], 3, 224, 224)
            logits = model(inputs.pixel_values.cuda()).logits[0]
            result = dict(
                logits=logits.cpu().numpy(),
                top_class=int(logits.argmax()),
                top_score=float(logits.softmax(-1).max()),
            )
            np.savez(
                tmp_path / f"reference-{i}.npz",
                pixel_values=inputs.pixel_values.numpy(),
                logits=result["logits"],
            )
            results.append(result)
    assert not np.array_equal(results[0]["logits"], results[1]["logits"])
    assert not np.array_equal(results[0]["logits"], results[2]["logits"])
    del model, inputs, logits
    gc.collect()
    torch.cuda.empty_cache()
    return results


def test_official_checkpoint_e2e(case_name, tmp_path):
    from families.vivit.tests.math_check import check_stages
    from PIL import Image

    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32"
    check_stages(manifest["precision"])
    root = checkpoint(manifest)
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    command = ["cmake", "--build", str(native_build), "--target", "vivit_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=1800)
    binary = os.environ.get("TRTMC_BINARY", str(runtime / "trtmc"))
    assert resolve_family(load_model_metadata(root))[0] == manifest["family"]
    assert (runtime / "libtrtmc_model_vivit.so").is_file()
    video = clips()
    record_evidence(
        "inputs",
        dict(
            manifest=manifest,
            case=case,
            fixtures=["panning photo", "moving RGB pattern", "reverse photo", "repeat photo"],
        ),
    )
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=manifest["hf_id"], hf_revision=manifest["hf_revision"]),
    )
    with evidence_stage("reference"):
        expected = reference(root, video, case, tmp_path, manifest)
    record_evidence(
        "reference",
        [
            dict(logits=r["logits"].tolist(), top_class=r["top_class"], top_score=r["top_score"])
            for r in expected
        ],
    )
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                manifest["family"],
                manifest["task"],
                manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                quantization=manifest.get("quantization"),
            )
        )
    requests = []
    for i, clip in enumerate(video):
        frames = []
        for j, image in enumerate(clip):
            path = tmp_path / f"frame-{i}-{j}.rgb"
            image.tofile(path)
            frames.append(dict(file=str(path), height=image.shape[0], width=image.shape[1]))
        requests.append(frames)
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(native_build / "vivit_e2e"), str(bundle), str(runtime), str(path), str(tmp_path)]
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        actual = json.loads(completed.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    assert len(actual) == len(expected) and actual[0] == actual[-1]
    for i, (observed, wanted) in enumerate(zip(actual, expected)):
        pixels = np.fromfile(tmp_path / f"preprocess-{i}.bin", dtype=np.float32).reshape(
            1, case["frames"], 3, 224, 224
        )
        reference_pixels = np.load(tmp_path / f"reference-{i}.npz")["pixel_values"]
        np.testing.assert_allclose(
            pixels, reference_pixels, atol=case["max_preprocess_abs_error"], rtol=0
        )
        assert len(observed["logits"]) == 400
        error = float(np.abs(np.asarray(observed["logits"]) - wanted["logits"]).max())
        print(
            f"vivit clip {i}: logit error {error:.5f}, top score "
            f"{observed['top_score']:.5f} / {wanted['top_score']:.5f}, "
            f"top class {observed['top_class']} / {wanted['top_class']}"
        )
        np.testing.assert_allclose(
            observed["logits"],
            wanted["logits"],
            atol=case["max_logits_abs_error"],
            rtol=case["logits_rtol"],
        )
        assert observed["top_class"] == wanted["top_class"]
        assert abs(observed["top_score"] - wanted["top_score"]) <= case["max_probability_abs_error"]
    with evidence_stage("cli"):
        command = [
            binary,
            "classify-video",
            str(bundle),
            "--runtime-root",
            str(runtime),
        ]
        for j, image in enumerate(video[0]):
            frame = tmp_path / f"cli-frame-{j}.png"
            Image.fromarray(image).save(frame)
            command.extend(["--frame", str(frame)])
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        result = json.loads(completed.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
        np.testing.assert_allclose(
            result["logits"],
            expected[0]["logits"],
            atol=case["max_logits_abs_error"],
            rtol=case["logits_rtol"],
        )
        assert result["top_class"] == expected[0]["top_class"]
        assert (
            abs(result["top_score"] - expected[0]["top_score"]) <= case["max_probability_abs_error"]
        )
    record_evidence("native", actual)
