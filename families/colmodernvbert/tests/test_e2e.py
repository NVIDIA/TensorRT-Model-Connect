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

ROOT=Path(__file__).parent
MANIFESTS=[json.loads(path.read_text()) for path in sorted((ROOT/"manifests").glob("*.json"))]
MANIFEST=MANIFESTS[0]
CASES={case["name"]:(manifest,case) for manifest in MANIFESTS for case in manifest["testcases"]}


def selected(config, case):
    manifest = CASES[case["name"]][0]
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
    explicit=os.environ.get("TRTMC_COLMODERNVBERT_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MANIFEST["hf_id"],revision=MANIFEST["hf_revision"],local_files_only=True))


@pytest.fixture(scope="module")
def bundles(checkpoint,tmp_path_factory):
    built={}
    def bundle(manifest):
        if manifest["name"] not in built:
            target=tmp_path_factory.mktemp("colmodernvbert")/manifest["bundle"]
            with evidence_stage("build"):
                build(BuildRequest(model_dir=checkpoint,output_path=target,family=manifest["family"],
                    task=manifest["task"],precision=manifest["precision"],
                    tensor_parallel_size=manifest["tensor_parallel_size"]))
            built[manifest["name"]]=target
        return built[manifest["name"]]
    return bundle


@pytest.fixture(scope="module")
def reference(checkpoint):
    from fastembed.late_interaction_multimodal.colmodernvbert import ColModernVBERT
    return ColModernVBERT("Qdrant/colmodernvbert",specific_model_path=str(checkpoint),
        threads=8,providers=["CPUExecutionProvider"],local_files_only=True)



@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    manifest, case = CASES[case_name]
    if not selected(request.config,case):
        pytest.skip("real E2E requires an explicit selection")
    directory=request.getfixturevalue("checkpoint")
    target=request.getfixturevalue("bundles")(manifest)
    model=request.getfixturevalue("reference")
    image=Image.open(ROOT/"fixtures"/case["fixture"]).convert("RGB")
    pixels=tmp_path/"pixels.u8"
    pixels.write_bytes(np.asarray(image,dtype=np.uint8).tobytes())
    source,destination=tmp_path/"input.json",tmp_path/"output.json"
    source.write_text(json.dumps({"pixels_file":str(pixels),"height":image.height,"width":image.width,"query":case["query"]}))
    record_evidence("inputs",{"manifest":manifest,"case":case})
    record_evidence("checkpoint",{"model_dir":str(directory),"hf_id":manifest["hf_id"],"hf_revision":manifest["hf_revision"]})
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    assert (runtime / "libtrtmc_model_colmodernvbert.so").is_file(), runtime
    native = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime)
    loader_paths = [str(runtime)]
    if inherited := os.environ.get("LD_LIBRARY_PATH"):
        loader_paths.append(inherited)
    native_env = {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(loader_paths)}
    with evidence_stage("native"):
        subprocess.run(
            [str(native / "test_colmodernvbert_sdk_cpp"), str(target), str(runtime),
             str(source), str(destination)],
            check=True, capture_output=True, text=True, timeout=300, env=native_env,
        )
        actual=json.loads(destination.read_text())
    with evidence_stage("reference"):
        queries=next(model.embed_text([case["query"]],batch_size=1))
        documents=next(model.embed_image([image],batch_size=1))
        expected=(queries@documents.T).max(axis=1).sum().item()
        expected_pixels=np.stack(model.processor([image])[0])
    # FP32 matches the publisher within 0.01; FP16 cases state their own bound.
    bound=case.get("max_score_error",0.01)
    record_evidence("thresholds",{"absolute_score_error":bound})
    with evidence_stage("compare"):
        actual_pixels=np.fromfile(str(destination)+".pixels.f32",dtype=np.float32).reshape(17,3,512,512)
        np.testing.assert_allclose(actual_pixels,expected_pixels,atol=2/255+1e-6,rtol=0)
        assert actual["kind"]==3
        assert np.isfinite(actual["score"]) and np.isfinite(expected)
        assert abs(actual["score"]-expected)<=bound
    record_evidence("native",actual)
    record_evidence("reference",{"score":expected})
