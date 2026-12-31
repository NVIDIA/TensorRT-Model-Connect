# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Pixio checkpoint through the native image-feature Task and official reference."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# Bounds against the Transformers float32 reference. The fp32 engine keeps the
# original exact bounds; a case may widen them (``max_abs``, ``min_cosine``). fp16
# measured on B200 and B300 (TensorRT 11.5), both images: largest feature error
# 0.015 to 0.019 and cosine 0.999995 or higher (bounds 0.05 and 0.9999).
MAX_ABS = 0.005
MIN_COSINE = 0.99999


def selected(config, manifest, case):
    names = set()
    for option in ("--e2e-model", "--e2e-testcase"):
        for raw in config.getoption(option) or []:
            names.update(value.strip() for value in raw.split(",") if value.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        names.update(line.strip() for line in Path(models_file).read_text().splitlines()
                     if line.strip() and not line.lstrip().startswith("#"))
    return (not names and os.environ.get("TRTMC_E2E") == "1") or bool(
        names & {manifest["family"], manifest["name"], case["name"]})


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_PIXIO_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download

    revisions = {(manifest["hf_id"], manifest["hf_revision"]) for manifest in MANIFESTS}
    assert len(revisions) == 1
    hf_id, revision = revisions.pop()
    return Path(snapshot_download(hf_id, revision=revision, local_files_only=True))


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    built = {}

    def get(manifest):
        if manifest["name"] not in built:
            path = tmp_path_factory.mktemp("pixio") / manifest["bundle"]
            with evidence_stage("build"):
                build(BuildRequest(model_dir=checkpoint, output_path=path, family=manifest["family"],
                                   task=manifest["task"], precision=manifest["precision"],
                                   tensor_parallel_size=manifest["tensor_parallel_size"]))
            built[manifest["name"]] = path
        return built[manifest["name"]]

    return get


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from transformers import AutoModel

    assert torch.cuda.is_available()
    torch.set_float32_matmul_precision("highest")
    return AutoModel.from_pretrained(checkpoint, local_files_only=True, dtype=torch.float32).cuda().eval()


def image(pattern, path):
    from PIL import Image

    y, x = np.indices((57, 91))
    pixels = np.stack([(x * 3 + y * 7) % 256, (x * 11 + y * 2) % 256,
                       ((x // 7 + y // 9) % 2) * 255], axis=-1).astype(np.uint8)
    if pattern == "mirrored":
        pixels = pixels[:, ::-1]
    elif pattern != "gradient":
        raise ValueError(pattern)
    result = Image.fromarray(pixels)
    result.save(path)
    return result


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    manifest, case = CASES[case_name]
    if not selected(request.config, manifest, case):
        pytest.skip("real E2E requires an explicit selection")
    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundles")(manifest)
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence("checkpoint", {"model_dir": str(directory), "hf_id": manifest["hf_id"],
                                   "hf_revision": manifest["hf_revision"]})
    path = tmp_path / "input.png"
    source = image(case["image_pattern"], path)
    with evidence_stage("native"):
        completed = subprocess.run([os.environ["TRTMC_BINARY"], "extract-features", str(target),
            "--runtime-root", os.environ["TRTMC_RUNTIME_ROOT"], "--task", manifest["task"],
            "--image", str(path)], check=True, capture_output=True, text=True, timeout=120)
        actual = json.loads(completed.stdout)
    record_evidence("native", actual)
    import torch
    from transformers import AutoImageProcessor

    with evidence_stage("reference"):
        model = request.getfixturevalue("reference")
        processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True, use_fast=False)
        inputs = processor(images=source, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            expected = model(**inputs)
        hidden = expected.last_hidden_state.float().cpu().numpy()
        pooled = expected.pooler_output.float().cpu().numpy()[0]
    native = np.asarray(actual["last_hidden_state"]).reshape(actual["last_hidden_state_shape"])
    record_evidence("reference", {"last_hidden_state": hidden.tolist(), "pooler_output": pooled.tolist()})
    max_abs, min_cosine = case.get("max_abs", MAX_ABS), case.get("min_cosine", MIN_COSINE)
    record_evidence("thresholds", {"max_abs": max_abs, "cosine": min_cosine})
    with evidence_stage("compare"):
        assert native.shape == hidden.shape == (1, 264, 1280)
        assert np.isfinite(native).all()
        print(f"PIXIO_E2E {case_name} max_abs={np.abs(native - hidden).max():.3e} "
              f"pooled_max_abs={np.abs(np.asarray(actual['pooler_output']) - pooled).max():.3e}")
        np.testing.assert_allclose(native, hidden, atol=max_abs, rtol=0)
        cosine = np.dot(native.ravel(), hidden.ravel()) / (np.linalg.norm(native) * np.linalg.norm(hidden))
        print(f"PIXIO_E2E {case_name} cosine={cosine:.7f}")
        assert cosine >= min_cosine
        np.testing.assert_allclose(actual["pooler_output"], pooled, atol=max_abs, rtol=0)
        np.testing.assert_allclose(actual["pooler_output"], native[0, :8].mean(axis=0), atol=1e-5, rtol=0)
        assert actual["pooling"] == "mean_class_tokens" and actual["normalization"] == "none"
        tokens = actual["tokens"]
        assert [token["role"] for token in tokens[:8]] == ["class"] * 8
        assert [token["role"] for token in tokens[8:]] == ["patch"] * 256
        assert [(token["grid_row"], token["grid_column"]) for token in tokens[8:]] == [
            (row, column) for row in range(16) for column in range(16)]
        np.testing.assert_allclose(tokens[8]["source_normalized_box"], [0, 0, 1 / 16, 1 / 16], atol=1e-7)
        np.testing.assert_allclose(tokens[-1]["source_normalized_box"], [15 / 16, 15 / 16, 1, 1], atol=1e-7)
