# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PVT processor, spatial-reduction graph, and native classification Task parity."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFEST = json.loads((Path(__file__).parent / "manifests/pvt-tiny.json").read_text())


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models = set()
    for value in metafunc.config.getoption("--e2e-model"):
        models.update(value.split(","))
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        models.update(Path(models_file).read_text().splitlines())
    cases = set()
    for value in metafunc.config.getoption("--e2e-testcase"):
        cases.update(value.split(","))
    parameters = []
    for case in MANIFEST["testcases"]:
        if models and not models.intersection({"pvt", MANIFEST["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if models or cases else [pytest.mark.skip(reason="select PVT E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    explicit = os.environ.get("TRTMC_PVT_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  local_files_only=True))


def test_official_checkpoint_e2e(case_name, tmp_path):
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    import torch
    from transformers import PvtForImageClassification, PvtImageProcessor

    assert case["reference_precision"] == "fp32"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = _checkpoint()
    assert resolve_family(load_model_metadata(root))[0] == MANIFEST["family"]
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    command = ["cmake", "--build", str(native_build), "--target", "pvt_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=1800)
    assert (runtime / "libtrtmc_model_pvt.so").is_file()
    consumer = native_build / "pvt_e2e"
    assert consumer.is_file()
    generator = np.random.default_rng(case["fixture_seed"])
    images = [generator.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
              for height, width in case["image_shapes"]]
    images.append(images[0])
    record_evidence("inputs", {"manifest": MANIFEST, "case": case, "images": images})
    record_evidence("checkpoint", {"model_dir": str(root), "hf_id": MANIFEST["hf_id"],
                                    "hf_revision": MANIFEST["hf_revision"]})
    with evidence_stage("reference"):
        processor = PvtImageProcessor.from_pretrained(root, local_files_only=True)
        model = PvtForImageClassification.from_pretrained(root, dtype=torch.float32,
                   trust_remote_code=False).cuda().eval()
        reference = []
        for image in images:
            inputs = processor(images=image, return_tensors="pt")
            with torch.inference_mode():
                logits = model(**{name: tensor.cuda() for name, tensor in inputs.items()}).logits[0]
            reference.append({"pixel_values": inputs.pixel_values.numpy(),
                "logits": logits.cpu().numpy(), "top_class": int(logits.argmax()),
                "top_score": float(logits.softmax(dim=-1).max())})
        assert not np.array_equal(reference[0]["logits"], reference[1]["logits"])
    record_evidence("reference", reference)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(root, bundle, MANIFEST["family"], MANIFEST["task"], MANIFEST["precision"],
                           tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"height": image.shape[0], "width": image.shape[1],
        "pixels": (image.astype(np.float32) / 255).reshape(-1).tolist()} for image in images]))
    with evidence_stage("native"):
        command = [str(consumer), str(bundle), str(runtime), str(requests), str(tmp_path)]
        completed = subprocess.run(command, check=True, text=True, capture_output=True, timeout=300)
        record_evidence("commands", {"argv": command})
        actual = json.loads(completed.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert len(actual) == len(reference)
        for index, (result, expected) in enumerate(zip(actual, reference)):
            pixels = np.fromfile(tmp_path / f"preprocess-{index}.bin", dtype=np.float32).reshape(1, 3, 224, 224)
            np.testing.assert_allclose(pixels, expected["pixel_values"], rtol=0,
                                       atol=case["max_preprocess_abs_error"])
            logits = np.asarray(result["logits"], dtype=np.float32)
            assert logits.shape == (1000,) and np.isfinite(logits).all()
            np.testing.assert_allclose(logits, expected["logits"], rtol=0, atol=case["max_logits_abs_error"])
            assert result["top_class"] == expected["top_class"]
            assert abs(result["top_score"] - expected["top_score"]) <= case["max_probability_abs_error"]
        assert actual[0] == actual[2]
