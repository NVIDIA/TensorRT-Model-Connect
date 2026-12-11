# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent full checkpoint-to-SDK ImageNet logit comparison."""
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from families.dinat.tests.reference_runner import reference_interpreter

ROOT=Path(__file__).parent
MANIFEST=json.loads((ROOT/"manifests/dinat-tiny-in1k-fp32.json").read_text())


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
    explicit=os.environ.get("TRTMC_DINAT_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MANIFEST["hf_id"],revision=MANIFEST["hf_revision"],local_files_only=True))


@pytest.fixture(scope="module")
def bundle(checkpoint,tmp_path_factory):
    target=tmp_path_factory.mktemp("dinat")/MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir=checkpoint,output_path=target,family=MANIFEST["family"],
            task=MANIFEST["task"],precision=MANIFEST["precision"], tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    return target


@pytest.fixture(scope="module")
def reference():
    assert MANIFEST["reference_environment"] == "isolated"
    return reference_interpreter()


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    if not selected(request.config,case):
        pytest.skip("real E2E requires an explicit selection")
    directory=request.getfixturevalue("checkpoint")
    target=request.getfixturevalue("bundle")
    oracle, environment = request.getfixturevalue("reference")
    image=Image.open(ROOT/"fixtures/street.png").convert("RGB")
    if case["mirror"]:
        image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    pixels=tmp_path/"pixels.u8"
    pixels.write_bytes(np.asarray(image,dtype=np.uint8).tobytes())
    source,destination=tmp_path/"input.json",tmp_path/"output.json"
    source.write_text(json.dumps({"pixels_file":str(pixels),"height":image.height,"width":image.width}))
    record_evidence("inputs",{"manifest":MANIFEST,"case":case})
    record_evidence("checkpoint",{"model_dir":str(directory),"hf_id":MANIFEST["hf_id"],"hf_revision":MANIFEST["hf_revision"]})
    runtime=Path(os.environ["TRTMC_RUNTIME_ROOT"])
    with evidence_stage("native"):
        subprocess.run([str(Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime) / "test_dinat_sdk_cpp"),str(target),str(runtime),str(source),str(destination)],check=True,capture_output=True,text=True,timeout=300)
        actual=json.loads(destination.read_text())
    with evidence_stage("reference"):
        reference_image=tmp_path/"reference.png"
        image.save(reference_image)
        reference_output=tmp_path/"reference.npy"
        subprocess.run([oracle,str(ROOT/"reference.py"),"logits",str(directory),str(reference_output),str(reference_image)],
            check=True,capture_output=True,text=True,env=environment,timeout=120)
        expected=np.load(reference_output)
    record_evidence("thresholds",{"absolute_logit_error":0.001,"cosine_similarity":0.99999})
    with evidence_stage("compare"):
        scores=np.asarray(actual["scores"],dtype=np.float32)
        assert actual["kind"]==1
        labels=json.loads((directory/"config.json").read_text())["id2label"]
        assert actual["labels"]==[labels[str(index)] for index in range(1000)]
        assert actual["vocabulary_id"]==MANIFEST["hf_id"]
        np.testing.assert_allclose(scores,expected,atol=0.001,rtol=0)
        cosine=np.dot(scores.astype(np.float64),expected.astype(np.float64))/(np.linalg.norm(scores.astype(np.float64))*np.linalg.norm(expected.astype(np.float64)))
        assert cosine>=0.99999
    record_evidence("native",actual)
    record_evidence("reference",{"shape":list(expected.shape),"maximum_logit_error":float(np.max(np.abs(scores-expected)))})
