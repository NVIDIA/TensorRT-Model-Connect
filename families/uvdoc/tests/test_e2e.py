# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full learned mesh prediction and original-resolution image rectification."""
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
MANIFEST = json.loads((ROOT / "manifests/uvdoc-fp32.json").read_text())


def selected(config, case):
    names = set()
    for option in ("--e2e-model", "--e2e-testcase"):
        for raw in config.getoption(option) or []:
            names.update(value.strip() for value in raw.split(",") if value.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        names.update(line.strip() for line in Path(models_file).read_text().splitlines()
                     if line.strip() and not line.lstrip().startswith("#"))
    return (not names and os.environ.get("TRTMC_E2E") == "1") or bool(
        names & {MANIFEST["family"], MANIFEST["name"], case["name"]})


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_UVDOC_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True))


@pytest.fixture(scope="module")
def bundle(checkpoint, tmp_path_factory):
    target = tmp_path_factory.mktemp("uvdoc") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir=checkpoint, output_path=target, family=MANIFEST["family"],
            task=MANIFEST["task"], precision=MANIFEST["precision"], tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    return target


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from transformers import UVDocModel, UVDocImageProcessor
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model = UVDocModel.from_pretrained(checkpoint, local_files_only=True, dtype="float32").cuda().eval()
    processor = UVDocImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    return model, processor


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
    image = Image.open(ROOT / case["image"]).convert("RGB").resize((case["width"], case["height"]))
    raw = tmp_path / "image.u8"
    raw.write_bytes(np.asarray(image, dtype=np.uint8).tobytes())
    data = {"pixels_file": str(raw), "height": image.height, "width": image.width}
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(data))
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    command = [str(Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime) / "test_uvdoc_sdk_cpp"), str(target), str(runtime), str(source), str(destination)]
    with evidence_stage("native"):
        subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
        metadata = json.loads(destination.read_text())
        actual = np.fromfile(str(destination) + ".f32", dtype=np.float32).reshape(image.height, image.width, 3)
    import torch
    with evidence_stage("reference"), torch.inference_mode():
        inputs = processor(image, return_tensors="pt").to("cuda")
        prediction = model(pixel_values=inputs.pixel_values).last_hidden_state
        expected = processor.post_process_document_rectification(prediction, inputs.original_images)[0]["images"]
        expected = expected.cpu().numpy().astype(np.float32) / 255
    record_evidence("thresholds", {"pixel_absolute_error": 2 / 255 + 1e-6, "mean_absolute_error": 0.003})
    with evidence_stage("compare"):
        assert metadata == {"height": image.height, "width": image.width, "channels": 3}
        assert actual.shape == expected.shape and np.isfinite(actual).all()
        assert actual.min() >= 0 and actual.max() <= 1
        np.testing.assert_allclose(actual, expected, atol=2 / 255 + 1e-6, rtol=0)
        assert np.abs(actual - expected).mean() <= 0.003
    record_evidence("native", {"pixels": str(destination) + ".f32"})
    record_evidence("reference", {"shape": list(expected.shape)})
    source.write_text(json.dumps(dict(data, prompt="change the content")))
    rejected = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert rejected.returncode != 0 and "one image, empty text" in rejected.stderr
