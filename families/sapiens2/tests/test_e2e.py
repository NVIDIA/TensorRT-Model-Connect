# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned pose checkpoint through native regions, keypoints and CLI."""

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
assert len({manifest["hf_revision"] for manifest in MANIFESTS}) == 1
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
        if models and not models.intersection({"sapiens2", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select SAPIENS2 E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_SAPIENS2_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def fixtures():
    from PIL import Image

    source = Image.open(Path(__file__).parent / "data/person.jpg").convert("RGB")
    image = np.array(source, copy=True)
    mirror = np.array(source.transpose(Image.Transpose.FLIP_LEFT_RIGHT), copy=True)
    large = np.array(
        source.resize((source.width * 4, source.height * 4), Image.Resampling.BILINEAR), copy=True
    )
    # Supply half-step values on the processor's 0–255 scale.
    fractional = np.minimum(image.astype(np.float32) + 0.5, 255)
    return [
        (image, []),
        (fractional, [[196, 65, 187, 250]]),
        (mirror, [[180, 25, 220, 300], [90, 20, 380, 310]]),
        (large, [[784, 260, 748, 1000]]),
        (image, []),
    ]


def reference(root, requests, case, tmp_path):
    import torch
    from transformers import Sapiens2ForPoseEstimation, Sapiens2ImageProcessor
    from safetensors.numpy import load_file
    from families.sapiens2.model import normalize_weights

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    processor = Sapiens2ImageProcessor.from_pretrained(root, local_files_only=True)
    model, info = Sapiens2ForPoseEstimation.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert (
        not info["missing_keys"]
        and not info["mismatched_keys"]
        and not info["error_msgs"]
        and not info["unexpected_keys"]
    )
    normalized = normalize_weights(load_file(str(root / "model.safetensors")))
    loaded = model.state_dict()
    assert normalized.keys() == loaded.keys()
    for name, value in normalized.items():
        np.testing.assert_array_equal(value, loaded[name].detach().numpy())
    del normalized, loaded
    model = model.cuda().eval()
    results = []
    with torch.inference_mode():
        for i, (image, regions) in enumerate(requests):
            h, w = image.shape[:2]
            boxes = regions or [[0, 0, w, h]]
            inputs = processor(image, boxes=[boxes], return_tensors="pt")
            assert inputs["pixel_values"].shape == (len(boxes), 3, 1024, 768)
            np.save(tmp_path / f"reference-pixels-{i}.npy", inputs["pixel_values"].numpy())
            # Batch size one is the published TensorRT profile, including multiple regions.
            instances = []
            for j, box in enumerate(boxes):
                output = model(pixel_values=inputs["pixel_values"][j : j + 1].cuda())
                heatmaps = output.heatmaps.cpu().numpy()
                assert heatmaps.shape == (1, 308, 256, 192) and np.isfinite(heatmaps).all()
                np.save(tmp_path / f"reference-heatmaps-{i}-{j}.npy", heatmaps)
                pose = processor.post_process_pose_estimation(
                    output, boxes=[[box]], threshold=case["score_threshold"]
                )[0][0]
                points = pose["keypoints"].cpu().numpy()
                scores = pose["scores"].cpu().numpy()
                labels = pose["labels"].cpu().tolist()
                assert np.isfinite(points).all() and len(labels) > 100
                instances.append(
                    dict(
                        box=pose["bbox"].cpu().tolist(),
                        keypoints=[
                            dict(x=float(p[0]), y=float(p[1]), score=float(s), label=label)
                            for p, s, label in zip(points, scores, labels)
                        ],
                    )
                )
            results.append(dict(instances=instances, height=h, width=w))
    del model, inputs, output
    gc.collect()
    torch.cuda.empty_cache()
    return results, processor


def compare(actual, expected, case):
    """Keypoints whose reference score reaches ``keypoint_min_score`` (default: all) must lie
    within ``keypoint_atol`` source pixels; every score within ``score_atol`` + ``score_rtol``."""
    assert actual["height"] == expected["height"] and actual["width"] == expected["width"]
    assert len(actual["instances"]) == len(expected["instances"])
    for observed, wanted in zip(actual["instances"], expected["instances"]):
        assert observed["box"] == wanted["box"]
        assert [p["label"] for p in observed["keypoints"]] == [
            p["label"] for p in wanted["keypoints"]
        ]
        checked = [
            i
            for i, p in enumerate(wanted["keypoints"])
            if p["score"] >= case.get("keypoint_min_score", -np.inf)
        ]
        assert len(checked) >= case.get("keypoint_min_count", 0)
        points = np.array([[p["x"], p["y"]] for p in observed["keypoints"]])
        reference = np.array([[p["x"], p["y"]] for p in wanted["keypoints"]])
        error = np.abs(points - reference).max(axis=1)
        print(
            f"keypoint error max {error[checked].max():.4g} over {len(checked)} checked, "
            f"{error.max():.4g} over all; score error max "
            f"{max(abs(p['score'] - q['score']) for p, q in zip(observed['keypoints'], wanted['keypoints'])):.4g}",
            flush=True,
        )
        np.testing.assert_allclose(
            points[checked], reference[checked], atol=case["keypoint_atol"], rtol=0
        )
        np.testing.assert_allclose(
            [p["score"] for p in observed["keypoints"]],
            [p["score"] for p in wanted["keypoints"]],
            atol=case["score_atol"],
            rtol=case["score_rtol"],
        )


def test_official_checkpoint_e2e(case_name, tmp_path):
    from families.sapiens2.tests.math_check import check_stages, check_postprocess
    from PIL import Image

    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32" and case["score_threshold"] == 0.0
    check_stages()
    check_postprocess()
    root = checkpoint()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = [
        "cmake",
        "--build",
        str(native_build),
        "--target",
        "sapiens2_e2e",
        "sapiens2_frontend",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    assert resolve_family(load_model_metadata(root))[0] == manifest["family"]
    assert (runtime / "libtrtmc_model_sapiens2.so").is_file()
    requests = fixtures()
    record_evidence("inputs", dict(manifest=manifest, case=case, regions=[r for _, r in requests]))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]),
    )
    with evidence_stage("reference"):
        expected, processor = reference(root, requests, case, tmp_path)
    assert expected[0] == expected[-1]
    record_evidence("reference", expected)
    descriptions = []
    for i, (image, regions) in enumerate(requests):
        h, w = image.shape[:2]
        path = tmp_path / f"image-{i}.f32"
        (image.astype(np.float32) / 255).tofile(path)
        descriptions.append(dict(file=str(path), height=h, width=w, regions=regions))
        pixels = np.load(tmp_path / f"reference-pixels-{i}.npy")
        for j, region in enumerate(regions or [[0, 0, w, h]]):
            spec = dict(
                file=str(path),
                height=h,
                width=w,
                region=region,
                mean=processor.image_mean,
                std=processor.image_std,
            )
            front = tmp_path / f"frontend-{i}-{j}.json"
            front.write_text(json.dumps(spec))
            out = tmp_path / f"pixels-{i}-{j}.f32"
            subprocess.run(
                [str(native_build / "sapiens2_frontend"), str(front), str(out)],
                check=True,
                timeout=60,
            )
            native = np.fromfile(out, dtype=np.float32).reshape(1, 3, 1024, 768)
            np.testing.assert_allclose(
                native, pixels[j : j + 1], atol=case["preprocess_atol"], rtol=0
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
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(descriptions))
    with evidence_stage("native"):
        command = [str(native_build / "sapiens2_e2e"), str(bundle), str(runtime), str(inputs)]
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        actual = json.loads(completed.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    assert len(actual) == len(expected) and actual[0] == actual[-1]
    for observed, wanted in zip(actual, expected):
        compare(observed, wanted, case)
    png = tmp_path / "image.png"
    Image.fromarray(requests[0][0]).save(png)
    with evidence_stage("cli"):
        command = [
            str(Path(os.environ.get("TRTMC_BINARY", runtime / "trtmc"))),
            "detect-keypoints",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--image",
            str(png),
        ]
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        actual_cli = json.loads(completed.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
        compare(actual_cli, expected[0], case)
    record_evidence("native", actual)
