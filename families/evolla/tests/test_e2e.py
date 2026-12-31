# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete native protein question answering against the original checkpoint."""

import json
import os
from pathlib import Path
import subprocess
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFESTS = {
    path.stem: json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))
}
CASES = {
    case["name"]: (manifest, case)
    for manifest in MANIFESTS.values()
    for case in manifest["testcases"]
}
assert len(CASES) == sum(len(manifest["testcases"]) for manifest in MANIFESTS.values())


def selected(config, manifest, case):
    names = set()
    for option in ["--e2e-model", "--e2e-testcase"]:
        for raw in config.getoption(option) or []:
            names.update(x.strip() for x in raw.split(",") if x.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        names.update(
            x.strip()
            for x in Path(models_file).read_text().splitlines()
            if x.strip() and not x.lstrip().startswith("#")
        )
    return (not names and os.environ.get("TRTMC_E2E") == "1") or bool(
        names & {manifest["family"], manifest["name"], case["name"]}
    )


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_EVOLLA_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download

    manifest = next(iter(MANIFESTS.values()))
    return Path(
        snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    """One bundle per manifest, built on first use: the manifests differ only in their precision and
    quantization."""

    root = tmp_path_factory.mktemp("evolla")
    built = {}

    def bundle(manifest):
        if manifest["name"] not in built:
            target = root / manifest["bundle"]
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
    import torch
    from transformers import EvollaForProteinText2Text, EvollaProcessor

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model = EvollaForProteinText2Text.from_pretrained(
        checkpoint, local_files_only=True, torch_dtype=torch.float32
    ).eval()
    processor = EvollaProcessor.from_pretrained(checkpoint, local_files_only=True)
    return model, processor


@pytest.mark.parametrize("case_name", list(CASES))
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    manifest, case = CASES[case_name]
    if not selected(request.config, manifest, case):
        pytest.skip("real E2E requires an explicit selection")
    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundles")(manifest)
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(directory),
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
        },
    )
    source, destination = tmp_path / "input.json", tmp_path / "native.json"
    data = {key: case[key] for key in ["amino_acids", "prompt", "max_new_tokens"]}
    if case["structure"]:
        data.update(
            structure_encoding="foldseek-3di", structure_tokens="#" * len(case["amino_acids"])
        )
    source.write_text(json.dumps(data))
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    with evidence_stage("native"):
        subprocess.run(
            [
                str(
                    Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime)
                    / "test_evolla_sdk_cpp"
                ),
                str(target),
                str(runtime),
                str(source),
                str(destination),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=300,
        )
    model, processor = request.getfixturevalue("reference")
    import torch

    messages = [
        {
            "role": "system",
            "content": "You are an AI expert that can answer any questions about protein.",
        },
        {"role": "user", "content": case["prompt"]},
    ]
    with evidence_stage("reference"), torch.inference_mode():
        model.cuda()
        try:
            inputs = processor(
                proteins=[
                    {"aa_seq": case["amino_acids"], "foldseek": "#" * len(case["amino_acids"])}
                ],
                messages_list=[messages],
                protein_max_length=256,
                text_max_length=512,
                return_tensors="pt",
            ).to("cuda")
            complete = model.generate(
                **inputs, max_new_tokens=case["max_new_tokens"], do_sample=False, use_cache=False
            )
            tokens = complete[0, inputs["input_ids"].shape[1] :].tolist()
            expected = {
                "text": processor.tokenizer.decode(
                    tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
                ),
                "token_ids": tokens,
            }
        finally:
            model.cpu()
            torch.cuda.empty_cache()
    actual = json.loads(destination.read_text())
    # A half-precision or FP8 body follows the FP32 reference until the first near-tie of greedy decoding, so
    # those cases compare a fixed number of leading tokens instead of the whole answer.
    prefix = case.get("exact_prefix_tokens")
    record_evidence(
        "thresholds",
        {
            "exact_generated_token_ids": prefix is None,
            "exact_text": prefix is None,
            "exact_prefix_tokens": prefix,
            "frozen_original_text": case["expected_text"],
        },
    )
    with evidence_stage("compare"):
        assert expected["text"] == case["expected_text"]
        if prefix is None:
            assert actual == expected
        else:
            assert len(actual["token_ids"]) == len(expected["token_ids"])
            assert actual["token_ids"][:prefix] == expected["token_ids"][:prefix]
    record_evidence("native", {"output": str(destination)})
    record_evidence("reference", expected)
