# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned UperNet checkpoint -> TensorRT bundle -> native Task -> semantic class masks."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    model_filters = set()
    for value in metafunc.config.getoption("--e2e-model"):
        model_filters.update(value.split(","))
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(Path(models_file).read_text().splitlines())
    case_filters = set()
    for value in metafunc.config.getoption("--e2e-testcase"):
        case_filters.update(value.split(","))
    enabled = bool(model_filters or case_filters)
    parameters = []
    for manifest, case in CASES.values():
        if model_filters and not model_filters.intersection({"upernet", manifest["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select UperNet E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint(manifest):
    path = os.environ.get("TRTMC_UPERNET_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=manifest["hf_id"], revision=manifest["hf_revision"],
                                  local_files_only=True))


def _images(sizes):
    import numpy as np
    from PIL import Image

    images = []
    for index, (height, width) in enumerate(sizes):
        y, x = np.mgrid[:height, :width]
        values = np.stack(((x * 3 + y * 5 + index * 31) % 256,
                           (x // 9 * 17 + y * 2) % 256,
                           ((x > width // 2) * 137 + y // 7 * 13) % 256), axis=-1).astype(np.uint8)
        images.append(Image.fromarray(values))
    return [*images, images[0]]


def _reference(root, images):
    import torch
    from transformers import SegformerImageProcessor, UperNetForSemanticSegmentation

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = SegformerImageProcessor.from_pretrained(root)
    model = UperNetForSemanticSegmentation.from_pretrained(root, torch_dtype=torch.float32,
                                                          attn_implementation="eager").cuda().eval()
    results = []
    for image in images:
        pixels = processor(images=image, return_tensors="pt").pixel_values.cuda()
        with torch.inference_mode():
            output = model(pixel_values=pixels)
        mask = processor.post_process_semantic_segmentation(output, target_sizes=[(image.height, image.width)])[0]
        results.append({"pixels": pixels.cpu().numpy(), "logits": output.logits.cpu().numpy(),
                        "mask": mask.cpu().numpy()})
    del model, output, pixels
    torch.cuda.empty_cache()
    return results


def _evidence_outputs(outputs):
    return [
        {
            "pixels": output["pixels"],
            "logits_shape": list(output["logits"].shape),
            "logits_top_left": output["logits"][..., :8, :8],
            "mask": output["mask"],
        }
        for output in outputs
    ]


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest, case = CASES[case_name]
    import numpy as np

    from families.upernet.tests.graph_check import check_graph

    assert case["reference_precision"] == "fp32"
    check_graph()
    root = _checkpoint(manifest)
    assert resolve_family(load_model_metadata(root))[0] == manifest["family"]
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = ["cmake", "--build", str(native_build), "--target", "upernet_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    consumer = native_build / "upernet_e2e"
    assert consumer.is_file()
    images = _images(case["image_sizes"])
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence("checkpoint", {"model_dir": str(root), "hf_id": manifest["hf_id"],
                                   "hf_revision": manifest["hf_revision"]})
    with evidence_stage("reference"):
        expected = _reference(root, images)
    record_evidence("reference", _evidence_outputs(expected))
    assert not np.array_equal(expected[0]["mask"], expected[1]["mask"])
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(root, bundle, manifest["family"], manifest["task"], manifest["precision"],
                           tensor_parallel_size=manifest["tensor_parallel_size"],
                           quantization=manifest.get("quantization")))
    requests = []
    for index, image in enumerate(images):
        path = tmp_path / f"image{index}.f32"
        (np.asarray(image).astype(np.float32) / 255).tofile(path)
        requests.append({"path": str(path), "height": image.height, "width": image.width})
    request_path = tmp_path / "requests.json"
    request_path.write_text(json.dumps(requests))
    output_prefix = tmp_path / "native"
    command = [str(consumer), str(bundle), str(runtime), str(request_path), str(output_prefix)]
    record_evidence("commands", {"argv": command})
    with evidence_stage("native"):
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        results = json.loads(completed.stdout.strip().splitlines()[-1])
    assert len(results) == len(expected)
    observed = []
    for index, reference in enumerate(expected):
        observed.append({
            name: np.fromfile(f"{output_prefix}{index}.{name}", dtype=dtype).reshape(reference[name].shape)
            for name, dtype in (("pixels", np.float32), ("logits", np.float32), ("mask", np.int32))
        })
    record_evidence("native", _evidence_outputs(observed))
    agreements = []
    logit_errors = []
    with evidence_stage("compare"):
        for native, reference, image, outputs in zip(results, expected, images, observed, strict=True):
            assert native == {"height": image.height, "width": image.width}
            pixels, logits, mask = outputs["pixels"], outputs["logits"], outputs["mask"]
            np.testing.assert_allclose(pixels, reference["pixels"], atol=case["pixel_atol"], rtol=0)
            assert np.isfinite(logits).all()
            np.testing.assert_allclose(logits, reference["logits"], atol=case["logit_atol"], rtol=case["logit_rtol"])
            assert mask.min() >= 0 and mask.max() < logits.shape[1]
            agreement = float(np.mean(mask == reference["mask"]))
            assert agreement >= case["minimum_mask_agreement"]
            agreements.append(agreement)
            logit_errors.append(float(np.max(np.abs(logits - reference["logits"]))))
        first = np.fromfile(str(output_prefix) + "0.mask", dtype=np.int32)
        repeated = np.fromfile(str(output_prefix) + f"{len(images) - 1}.mask", dtype=np.int32)
        np.testing.assert_array_equal(first, repeated)
    record_evidence("mask_agreements", agreements)
    record_evidence("full_logits_max_abs_errors", logit_errors)
