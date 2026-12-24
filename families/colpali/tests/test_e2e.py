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

CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}

def selected(config, case_name):
    manifest = CASES[case_name][0]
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
    return (not models or bool(models & {manifest["family"], manifest["name"]})) and (
        not cases or case_name in cases
    )


@pytest.fixture(scope="module")
def checkpoint():
    explicit=os.environ.get("TRTMC_COLPALI_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MANIFEST["hf_id"],revision=MANIFEST["hf_revision"],local_files_only=True))


@pytest.fixture(scope="module")
def bundles(checkpoint,tmp_path_factory):
    built={}
    def bundle(manifest):
        if manifest["name"] not in built:
            target=tmp_path_factory.mktemp("colpali")/manifest["bundle"]
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=checkpoint,
                        output_path=target,
                        family=manifest["family"],
                        task=manifest["task"],
                        precision=manifest["precision"],
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                        quantization=manifest.get("quantization"),
                    )
                )
            built[manifest["name"]]=target
        return built[manifest["name"]]
    return bundle


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from transformers import ColPaliForRetrieval,ColPaliProcessor
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    model=ColPaliForRetrieval.from_pretrained(checkpoint,local_files_only=True,dtype=torch.float32,attn_implementation="eager").cuda().eval()
    processor=ColPaliProcessor.from_pretrained(checkpoint,local_files_only=True)
    processor.query_prefix = "Query: "
    return model,processor


@pytest.mark.parametrize("case_name", CASES)
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    if not selected(request.config, case_name):
        pytest.skip("real E2E requires an explicit selection")
    manifest, case = CASES[case_name]
    directory=request.getfixturevalue("checkpoint")
    target=request.getfixturevalue("bundles")(manifest)
    model,processor=request.getfixturevalue("reference")
    image=Image.open(ROOT/"fixtures"/case["fixture"]).convert("RGB")
    pixels=tmp_path/"pixels.u8"
    pixels.write_bytes(np.asarray(image,dtype=np.uint8).tobytes())
    source,destination=tmp_path/"input.json",tmp_path/"output.json"
    source.write_text(json.dumps({"pixels_file":str(pixels),"height":image.height,"width":image.width,"query":case["query"]}))
    record_evidence("inputs",{"manifest":manifest,"case":case})
    record_evidence("checkpoint",{"model_dir":str(directory),"hf_id":MANIFEST["hf_id"],"hf_revision":MANIFEST["hf_revision"]})
    runtime=Path(os.environ["TRTMC_RUNTIME_ROOT"])
    with evidence_stage("native"):
        subprocess.run([str(Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_colpali_sdk_cpp"),str(target),str(runtime),str(source),str(destination)],check=True,capture_output=True,text=True,timeout=300)
        actual=json.loads(destination.read_text())
    import torch
    with evidence_stage("reference"),torch.inference_mode():
        query_inputs=processor.process_queries(case["query"],return_tensors="pt").to("cuda")
        image_inputs=processor.process_images(image,return_tensors="pt").to("cuda")
        queries=model(**query_inputs,use_cache=False).embeddings
        documents=model(**image_inputs,use_cache=False).embeddings
        expected=processor.score_retrieval(queries,documents).item()
    # FP32 builds match the official model closely; reduced-precision cases set their bound.
    limit=case.get("max_score_error",0.01)
    record_evidence("thresholds",{"absolute_score_error":limit})
    with evidence_stage("compare"):
        assert actual["kind"]==3
        assert np.isfinite(actual["score"]) and np.isfinite(expected)
        assert abs(actual["score"]-expected)<=limit
    record_evidence("native",actual)
    record_evidence("reference",{"score":expected})
