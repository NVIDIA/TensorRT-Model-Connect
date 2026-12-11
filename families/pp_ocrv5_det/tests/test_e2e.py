# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare every probability and foreground label through the public SDK."""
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
MANIFEST = json.loads((ROOT / "manifests/pp-ocrv5-mobile-det-fp32.json").read_text())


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
    explicit = os.environ.get("TRTMC_PP_OCRV5_DET_MODEL_DIR")
    from huggingface_hub import snapshot_download

    pinned = Path(
        snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True)
    )
    if explicit and Path(explicit).resolve() != pinned.resolve():
        raise ValueError("checkpoint override must resolve to the pinned Hugging Face snapshot")
    return pinned


@pytest.fixture(scope="module")
def bundle(checkpoint, tmp_path_factory):
    target = tmp_path_factory.mktemp("ppdet") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir=checkpoint, output_path=target, family=MANIFEST["family"],
            task=MANIFEST["task"], precision=MANIFEST["precision"], tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    return target


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from transformers import PPOCRV5MobileDetForObjectDetection, AutoImageProcessor
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model = PPOCRV5MobileDetForObjectDetection.from_pretrained(checkpoint,
        local_files_only=True, dtype="float32").cuda().eval()
    processor = AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True)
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
    image = Image.new("RGB", (960, 960), "white")
    image.paste(Image.open(ROOT / case["image"]).convert("RGB"), (120, 250))
    image.paste(Image.open(ROOT / case["image"]).convert("RGB"), (200, 550))
    raw = tmp_path / "image.u8"
    raw.write_bytes(np.asarray(image, dtype=np.uint8).tobytes())
    data = {"pixels_file": str(raw), "height": 960, "width": 960, "threshold": case["threshold"]}
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(data))
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    command = [str(Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime) / "test_pp_ocrv5_det_sdk_cpp"), str(target), str(runtime),
        str(source), str(destination)]
    with evidence_stage("native"):
        subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
        metadata = json.loads(destination.read_text())
        scores = np.fromfile(str(destination) + ".f32", dtype=np.float32).reshape(2, 960, 960)
        labels = np.fromfile(str(destination) + ".i32", dtype=np.int32).reshape(960, 960)
    import torch
    with evidence_stage("reference"), torch.inference_mode():
        inputs = processor(image, return_tensors="pt").to("cuda")
        prediction = model(pixel_values=inputs.pixel_values).last_hidden_state[0, 0].float().cpu().numpy()
    record_evidence("thresholds", {"probability_absolute_error": 0.0005, "foreground_iou": 0.999})
    with evidence_stage("compare"):
        assert prediction.shape == (960, 960) and np.isfinite(scores).all()
        assert metadata == {"height": 960, "width": 960, "score_height": 960, "score_width": 960,
            "score_kind": 2, "class_ids": [0, 1]}
        np.testing.assert_allclose(scores[1], prediction, atol=0.0005, rtol=0)
        np.testing.assert_allclose(scores[0], 1 - prediction, atol=0.0005, rtol=0)
        wanted = prediction > case["threshold"]
        observed = labels == 1
        assert wanted.sum() > 100 and np.isin(labels, [0, 1]).all()
        iou = np.logical_and(observed, wanted).sum() / np.logical_or(observed, wanted).sum()
        assert iou >= 0.999
        np.testing.assert_array_equal(observed, scores[1] > case["threshold"])
    record_evidence("native", {"scores": str(destination) + ".f32", "labels": str(destination) + ".i32"})
    record_evidence("reference", {"shape": list(prediction.shape), "foreground_pixels": int(wanted.sum())})
    source.write_text(json.dumps(dict(data, threshold=1.5)))
    rejected = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert rejected.returncode != 0 and "mask_threshold must be finite" in rejected.stderr
