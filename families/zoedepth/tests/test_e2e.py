# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned ZoeDepth checkpoint, native monocular-depth Task and CLI parity."""

import gc
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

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
# Reference model and pinned checkpoint are shared by every manifest.
MANIFEST = MANIFESTS[0]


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
        if models and not models.intersection({"zoedepth", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select ZoeDepth E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_ZOEDEPTH_MODEL_DIR"):
        return Path(path), None
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    ), MANIFEST["hf_revision"]


def fixtures():
    images = []
    for i, (h, w) in enumerate(((384, 512), (480, 640), (384, 512))):
        y, x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        rgb = np.stack(
            [
                (3 * x + y + i * 71) % 256,
                (2 * y + x // 13 + i * 23) % 256,
                ((x // 17 + y // 11 + i) % 2) * 223 + 16,
            ],
            axis=2,
        ).astype(np.uint8)
        images.append(rgb)
    return images + [images[0].copy()]


def check_preprocessing(root, native_build, tmp_path):
    import torch
    from transformers import ZoeDepthImageProcessor

    processor = ZoeDepthImageProcessor.from_pretrained(root)
    for i, image in enumerate(fixtures()[:2]):
        source = tmp_path / f"pre-source-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(source)
        output = tmp_path / f"pre-result-{i}.f32"
        subprocess.run(
            [
                str(native_build / "zoedepth_preprocess"),
                "pre",
                str(source),
                *map(str, image.shape[:2]),
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        expected = processor(images=image, return_tensors="pt").pixel_values.numpy()
        actual = np.fromfile(output, np.float32).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
    raw = np.random.default_rng(375).uniform(0.2, 10, (1, 384, 512)).astype(np.float32)
    raw.tofile(tmp_path / "post-source.f32")
    for i, size in enumerate(((384, 512), (480, 640), (123, 157))):
        output = tmp_path / f"post-result-{i}.f32"
        subprocess.run(
            [
                str(native_build / "zoedepth_preprocess"),
                "post",
                str(tmp_path / "post-source.f32"),
                *map(str, size),
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        expected = processor.post_process_depth_estimation(
            SimpleNamespace(predicted_depth=torch.from_numpy(raw)), source_sizes=[size]
        )[0]["predicted_depth"].numpy()
        actual = np.fromfile(output, np.float32).reshape(size)
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)


def reference(root, images):
    import torch
    from transformers import ZoeDepthForDepthEstimation, ZoeDepthImageProcessor

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = ZoeDepthImageProcessor.from_pretrained(root)
    model = (
        ZoeDepthForDepthEstimation.from_pretrained(
            root,
            dtype=torch.float32,
            attn_implementation="eager",
            trust_remote_code=MANIFEST["trust_remote_code"],
        )
        .cuda()
        .eval()
    )
    expected, domains = [], []
    for image in images:
        inputs = processor(images=image, return_tensors="pt").to("cuda")
        assert tuple(inputs.pixel_values.shape) == (1, 3, 384, 512)
        with torch.inference_mode():
            outputs = model(**inputs)
            depth = processor.post_process_depth_estimation(
                outputs, source_sizes=[image.shape[:2]]
            )[0]["predicted_depth"]
        expected.append(depth.cpu().numpy().copy())
        domains.append(outputs.domain_logits.cpu().tolist())
    del model, outputs, inputs, depth
    gc.collect()
    torch.cuda.empty_cache()
    return expected, domains


@pytest.fixture(autouse=True)
def restore_torch_state():
    import torch

    threads = torch.get_num_threads()
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        with torch.random.fork_rng():
            yield
    finally:
        torch.set_num_threads(threads)
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


def test_official_checkpoint_e2e(case_name, tmp_path):
    from PIL import Image
    from families.zoedepth.tests.math_check import check_stages

    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32"
    check_stages(tmp_path)
    root, revision = checkpoint()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    command = ["cmake", "--build", str(native_build), "--target", "zoedepth_preprocess", "zoedepth_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=1800)
    binary = os.environ.get("TRTMC_BINARY", str(runtime / "trtmc"))
    assert resolve_family(load_model_metadata(root))[0] == "zoedepth"
    assert (runtime / "libtrtmc_model_zoedepth.so").is_file()
    check_preprocessing(root, native_build, tmp_path)
    images = fixtures()
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(root),
            "hf_id": manifest["hf_id"] if revision else None,
            "hf_revision": revision,
            "revision_verified": revision is not None,
        },
    )
    with evidence_stage("reference"):
        expected, domains = reference(root, images)
    for i, depth in enumerate(expected):
        assert np.isfinite(depth).all() and float(depth.min()) > 0 and float(depth.std()) > 1e-4
        depth.tofile(tmp_path / f"reference-{i}.f32")
    np.testing.assert_array_equal(expected[0], expected[-1])
    record_evidence(
        "reference",
        {
            "domains": domains,
            "files": [str(tmp_path / f"reference-{i}.f32") for i in range(len(images))],
        },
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
                max_sequence_length=manifest["max_sequence_length"],
                image_height=manifest["image_height"],
                image_width=manifest["image_width"],
                quantization=manifest.get("quantization"),
            )
        )
    requests = []
    for i, image in enumerate(images):
        path = tmp_path / f"input-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(path)
        requests.append({"file": str(path), "height": image.shape[0], "width": image.shape[1]})
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [
            str(native_build / "zoedepth_e2e"),
            str(bundle),
            str(runtime),
            str(inputs),
            str(tmp_path),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        actual = [{**item, "file": str(tmp_path / item["file"])} for item in actual]
        record_evidence("commands", {"argv": command})
        record_evidence("native", actual)
    assert len(actual) == len(expected)
    observed = []
    with evidence_stage("compare"):
        for item, depth in zip(actual, expected):
            values = np.fromfile(item["file"], np.float32).reshape(
                item["height"], item["width"]
            )
            assert np.isfinite(values).all()
            np.testing.assert_allclose(
                values, depth, atol=case["depth_atol"], rtol=case["depth_rtol"]
            )
            if "max_mean_relative_error" in case:
                # Per-pixel bounds of reduced precisions are loose; bound the map average too.
                relative = float(np.mean(np.abs(values - depth) / depth))
                assert relative <= case["max_mean_relative_error"], relative
            observed.append(values)
        np.testing.assert_array_equal(observed[0], observed[-1])
    path = tmp_path / "input.png"
    Image.fromarray(images[0]).save(path)
    with evidence_stage("cli"):
        command = [
            binary,
            "depth",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--image",
            str(path),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        np.testing.assert_allclose(
            np.asarray(cli["depth"]).reshape(cli["height"], cli["width"]),
            expected[0],
            atol=case["depth_atol"],
            rtol=case["depth_rtol"],
        )
        record_evidence("commands", {"argv": command})
