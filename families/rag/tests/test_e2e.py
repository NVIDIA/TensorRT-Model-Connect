# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare complete native answers with official RAG provided-context generation."""

import json
import os
from pathlib import Path
import subprocess
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# Every manifest pins the same checkpoint; only the build precision differs.
assert len({(manifest["hf_id"], manifest["hf_revision"]) for manifest in MANIFESTS}) == 1
MANIFEST = MANIFESTS[0]


def selected(config, manifest, case):
    names = set()
    for option in ("--e2e-model", "--e2e-testcase"):
        for raw in config.getoption(option) or []:
            names.update(value.strip() for value in raw.split(",") if value.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        names.update(
            line.strip()
            for line in Path(models_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return (not names and os.environ.get("TRTMC_E2E") == "1") or bool(
        names & {manifest["family"], manifest["name"], case["name"]}
    )


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_RAG_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    built = {}

    def get(manifest):
        if manifest["name"] not in built:
            target = tmp_path_factory.mktemp("rag") / manifest["bundle"]
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=checkpoint,
                        output_path=target,
                        family=manifest["family"],
                        task=manifest["task"],
                        precision=manifest["precision"],
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                    )
                )
            built[manifest["name"]] = target
        return built[manifest["name"]]

    return get


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from transformers import RagConfig, RagSequenceForGeneration, RagTokenizer

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    config = RagConfig.from_pretrained(checkpoint, local_files_only=True)
    config.n_docs = 1
    model = (
        RagSequenceForGeneration.from_pretrained(
            checkpoint, config=config, local_files_only=True, dtype=torch.float32
        )
        .cuda()
        .eval()
    )
    tokenizer = RagTokenizer.from_pretrained(
        checkpoint, config=config, local_files_only=True
    ).generator
    return model, tokenizer


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    manifest, case = CASES[case_name]
    if not selected(request.config, manifest, case):
        pytest.skip("real E2E requires an explicit selection")
    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundles")(manifest)
    model, tokenizer = request.getfixturevalue("reference")
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(directory),
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
        },
    )
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(
        json.dumps({key: case[key] for key in ("context", "question", "max_new_tokens")})
    )
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    with evidence_stage("native"):
        subprocess.run(
            [
                str(Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime) / "test_rag_sdk_cpp"),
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
    import torch
    from types import SimpleNamespace
    from transformers.models.rag.retrieval_rag import RagRetriever

    with evidence_stage("reference"), torch.inference_mode():
        formatter = SimpleNamespace(config=model.config, generator_tokenizer=tokenizer)
        ids, mask = RagRetriever.postprocess_docs(
            formatter,
            [{"title": [""], "text": [case["context"]]}],
            [case["question"]],
            model.generator.config.prefix,
            1,
            return_tensors="pt",
        )
        generated = model.generate(
            context_input_ids=ids.cuda(),
            context_attention_mask=mask.cuda(),
            doc_scores=torch.zeros((1, 1), device="cuda"),
            n_docs=1,
            num_beams=1,
            num_return_sequences=1,
            do_deduplication=False,
            max_new_tokens=case["max_new_tokens"],
            do_sample=False,
        )
        expected_ids = generated[0, 1:].tolist()
        expected_text = tokenizer.decode(
            expected_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
    record_evidence("thresholds", {"exact_generated_token_ids": True, "exact_answer_text": True})
    with evidence_stage("compare"):
        assert actual["token_ids"] == expected_ids
        assert actual["text"] == expected_text
        assert actual["text"].strip()
    record_evidence("native", actual)
    record_evidence("reference", {"token_ids": expected_ids, "text": expected_text})
