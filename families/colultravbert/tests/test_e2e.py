# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent full checkpoint-to-SDK document relevance comparison."""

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
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def selected(config, case_name):
    models = {
        name.strip()
        for raw in config.getoption("--e2e-model") or []
        for name in raw.split(",")
        if name.strip()
    }
    cases = {
        name.strip()
        for raw in config.getoption("--e2e-testcase") or []
        for name in raw.split(",")
        if name.strip()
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
    manifest = CASES[case_name][0]
    return (not models or bool(models & {manifest["family"], manifest["name"]})) and (
        not cases or case_name in cases
    )


@pytest.fixture(scope="module")
def checkpoint():
    from huggingface_hub import snapshot_download

    (source,) = {(manifest["hf_id"], manifest["hf_revision"]) for manifest in MANIFESTS}
    snapshot = Path(
        snapshot_download(source[0], revision=source[1], local_files_only=True)
    ).resolve()
    explicit = os.environ.get("TRTMC_COLULTRAVBERT_MODEL_DIR")
    if explicit and Path(explicit).resolve() != snapshot:
        raise ValueError(f"ColUltraVBERT E2E requires the cached snapshot {snapshot}")
    return snapshot


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    built = {}

    def bundle(manifest):
        if manifest["name"] not in built:
            target = tmp_path_factory.mktemp("colultravbert") / manifest["bundle"]
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=checkpoint,
                        output_path=target,
                        family=manifest["family"],
                        task=manifest["task"],
                        precision=manifest["precision"],
                        quantization=manifest.get("quantization"),
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                    )
                )
            built[manifest["name"]] = target
        return built[manifest["name"]]

    return bundle


@pytest.fixture(scope="module")
def reference(checkpoint):
    from sentence_transformers import MultiVectorEncoder
    import torch

    return MultiVectorEncoder(
        str(checkpoint),
        trust_remote_code=True,
        device="cpu",
        local_files_only=True,
        model_kwargs={"dtype": torch.float32, "attn_implementation": "eager"},
    )


@pytest.mark.parametrize("case_name", CASES)
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    if not selected(request.config, case_name):
        pytest.skip("real E2E requires an explicit selection")
    manifest, case = CASES[case_name]
    # Largest absolute MaxSim score error against the FP32 publisher reference.
    tolerance = case.get("max_score_error", 0.01)
    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundles")(manifest)
    model = request.getfixturevalue("reference")
    image = Image.open(ROOT / "fixtures" / case["fixture"]).convert("RGB")
    pixels = tmp_path / "pixels.u8"
    pixels.write_bytes(np.asarray(image, dtype=np.uint8).tobytes())
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(
        json.dumps(
            {
                "pixels_file": str(pixels),
                "height": image.height,
                "width": image.width,
                "query": case["query"],
            }
        )
    )
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(directory),
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
        },
    )
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    consumer = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_colultravbert_sdk_cpp"
    with evidence_stage("native"):
        subprocess.run(
            [
                str(consumer),
                str(target),
                str(runtime),
                str(source),
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
        actual = json.loads(destination.read_text())
    with evidence_stage("reference"):
        import torch

        with torch.inference_mode():
            queries = model.encode([case["query"]], task="query", show_progress_bar=False)[0]
            documents = model.encode([image], task="document", show_progress_bar=False)[0]
            expected = (queries @ documents.T).max(dim=1).values.sum().item()
            expected_pixels = model.preprocess([image], task="document")["pixel_values"][0].numpy()
    record_evidence("thresholds", {"absolute_score_error": tolerance})
    with evidence_stage("compare"):
        actual_pixels = np.fromfile(str(destination) + ".pixels.f32", dtype=np.float32).reshape(
            26, 3, 512, 512
        )
        np.testing.assert_allclose(actual_pixels, expected_pixels, atol=2 / 255 + 1e-6, rtol=0)
        assert actual["kind"] == 3
        assert np.isfinite(actual["score"]) and np.isfinite(expected)
        assert abs(actual["score"] - expected) <= tolerance
    record_evidence("native", actual)
    record_evidence("reference", {"score": expected})
