# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned complete OCR: native image preprocessing, TensorRT recognition and CTC."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/pp-ocrv5-server-rec-fp32.json").read_text())


def selected(config, case):
    models = {
        value.strip()
        for raw in config.getoption("--e2e-model") or []
        for value in raw.split(",")
        if value.strip()
    }
    cases = {
        value.strip()
        for raw in config.getoption("--e2e-testcase") or []
        for value in raw.split(",")
        if value.strip()
    }
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not models and not cases:
        return os.environ.get("TRTMC_E2E") == "1"
    return (
        (not models or bool(models & {MANIFEST["family"], MANIFEST["name"], case["name"]}))
        and (not cases or case["name"] in cases)
    )

@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_PP_OCRV5_REC_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True))


@pytest.fixture(scope="module")
def bundle(checkpoint, tmp_path_factory):
    target = tmp_path_factory.mktemp("ppocr") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir=checkpoint, output_path=target, family=MANIFEST["family"],
            task=MANIFEST["task"], precision=MANIFEST["precision"], tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    return target


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from transformers import PPOCRV5ServerRecForTextRecognition, PPOCRV5ServerRecImageProcessor
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model = PPOCRV5ServerRecForTextRecognition.from_pretrained(checkpoint,
        local_files_only=True, dtype="float32").cuda().eval()
    processor = PPOCRV5ServerRecImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    return model, processor


def invoke(bundle, data, tmp_path, *, check=True):
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(data))
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    result = subprocess.run([str(Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime) / "test_pp_ocrv5_rec_sdk_cpp"), str(bundle), str(runtime),
        str(source), str(destination)], capture_output=True, text=True, check=check, timeout=120)
    return json.loads(destination.read_text()) if check else result


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    if not selected(request.config, case):
        pytest.skip("real E2E requires an explicit selection")
    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundle")
    model, processor = request.getfixturevalue("reference")
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence("checkpoint", {"model_dir": str(directory), "hf_id": MANIFEST["hf_id"],
        "hf_revision": MANIFEST["hf_revision"]})
    image = Image.open(ROOT / case["image"]).convert("RGB")
    pixels = np.asarray(image, dtype=np.uint8)
    data = {"height": image.height, "width": image.width, "pixels": pixels.ravel().tolist()}
    with evidence_stage("native"):
        actual = invoke(target, data, tmp_path)
        raw = tmp_path / "pixels.f32"
        runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
        subprocess.run([str(Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime) / "test_pp_ocrv5_rec_preprocess_dump"),
            str(tmp_path / "input.json"), str(raw)], check=True, capture_output=True, text=True)
        native_pixels = np.fromfile(raw, dtype=np.float32).reshape(1, 3, 48, 320)
    import torch
    with evidence_stage("reference"), torch.inference_mode():
        inputs = processor(image, return_tensors="pt").to("cuda")
        predictions = model(**inputs)
        expected = processor.post_process_text_recognition(predictions)[0]
        raw_ids = predictions.last_hidden_state.argmax(-1)[0].cpu().tolist()
        ids = [value for index, value in enumerate(raw_ids)
               if value != 0 and (index == 0 or value != raw_ids[index - 1])]
    record_evidence("thresholds", {"text_exact_match": True, "token_ids_exact_match": True,
        "preprocessing_absolute_error": 2 / 255 + 1e-6})
    with evidence_stage("compare"):
        np.testing.assert_allclose(native_pixels, inputs.pixel_values.cpu().numpy(),
                                   atol=2 / 255 + 1e-6, rtol=0)
        assert expected["text"] == case["expected_text"]
        assert actual["text"] == expected["text"]
        assert actual["token_ids"] == ids and ids
    record_evidence("native", actual)
    record_evidence("reference", {"text": expected["text"], "token_ids": ids})
    rejected = invoke(target, dict(data, prompt="translate this"), tmp_path, check=False)
    assert rejected.returncode != 0 and "does not accept a text prompt" in rejected.stderr
