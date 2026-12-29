# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned MiniCPM3 checkpoint -> TensorRT bundle -> native Task -> exact greedy tokens."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/minicpm3-4b.json").read_text())


def pytest_generate_tests(metafunc):
    import pytest

    if "case_name" not in metafunc.fixturenames:
        return
    model_filters = set()
    for value in metafunc.config.getoption("--e2e-model"):
        model_filters.update(value.split(","))
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(Path(models_file).read_text().splitlines())
    case_filters = set()
    for value in metafunc.config.getoption("--e2e-testcase"):
        case_filters.update(value.split(","))
    enabled = bool(model_filters or case_filters)
    parameters = []
    for case in MANIFEST["testcases"]:
        if model_filters and not model_filters.intersection({"minicpm3", MANIFEST["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select MiniCPM3 E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                      local_files_only=True))
    override = os.environ.get("TRTMC_MINICPM3_MODEL_DIR")
    return snapshot, Path(override) if override else snapshot


def _reference(model_dir, prompts, max_new_tokens, logits_path=None):
    import torch
    from transformers import AutoTokenizer
    from families.minicpm3.tests.reference import reference_model

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False, local_files_only=True)
    model = reference_model(model_dir)
    results = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, num_beams=1, temperature=1.0, top_p=1.0, top_k=1,
                                    max_new_tokens=max_new_tokens,
                                    eos_token_id=model.config.eos_token_id,
                                    pad_token_id=model.config.pad_token_id if model.config.pad_token_id is not None else model.config.eos_token_id[0])
        ids = output[0, inputs.input_ids.shape[1]:].tolist()
        results.append({"source_ids": inputs.input_ids[0].tolist(), "token_ids": ids,
                        "text": tokenizer.decode(ids, skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)})
    if logits_path is not None:
        # Float32 logits that predict each reference token, for the teacher-forced comparison.
        rows = []
        for result in results:
            source, tokens = result["source_ids"], result["token_ids"]
            with torch.inference_mode():
                logits = model(torch.tensor([source + tokens[:-1]], device="cuda")).logits[0]
            rows.append(logits[len(source) - 1:].float().cpu().numpy())
        import numpy as np

        np.savez(logits_path, *rows)
    return results


def _check_native_tokenizer(model_dir, native_build, tmp_path):
    from transformers import AutoTokenizer

    texts = ["The capital of France is", "The model supports raw completion.",
             "Café e\u0301 1234567890 中文かな 한국어", " A\tB\n\nC / 42! 😀",
             "<|begin_of_text|>Hello<|end_of_text|>", ""]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False, local_files_only=True)
    path = tmp_path / "tokenizer-texts.json"
    path.write_text(json.dumps(texts, ensure_ascii=False))
    command = [str(native_build / "minicpm3_tokenizer"), str(model_dir / "tokenizer.json"), str(path)]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=60)
    assert json.loads(result.stdout) == [tokenizer.encode(text) for text in texts]


def _run_reference(snapshot, model_dir, native_build, work, case_name):
    from tools.ci.environment import prepared_python
    from tools.e2e_evidence import record_evidence

    repository = Path(__file__).resolve().parents[3]
    python = prepared_python(repository, "minicpm3", dict(os.environ))
    work.mkdir()
    environment = os.environ.copy()
    environment.pop("PYTHONHOME", None)
    environment["HF_MODULES_CACHE"] = str(work / "modules")
    environment["PYTHONPATH"] = os.pathsep.join(
        str(path) for path in (repository / "core/builder", repository)
    )
    command = [str(python), "-m", "families.minicpm3.tests.test_e2e",
               str(snapshot.resolve()), str(model_dir.resolve()), str(native_build.resolve()),
               str(work), case_name]
    record_evidence("commands", {"argv": command})
    try:
        subprocess.run(command, check=True, env=environment, cwd=repository, timeout=1800)
    except BaseException:
        shutil.rmtree(work / "checkpoint", ignore_errors=True)
        raise
    record_evidence("reference_environment", json.loads((work / "environment.json").read_text()))
    return json.loads((work / "reference.json").read_text())


def test_official_checkpoint_e2e(case_name, tmp_path):
    from tools.e2e_evidence import evidence_stage, record_evidence

    case = next(item for item in MANIFEST["testcases"] if item["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    exact = case.get("exact_tokens", True)
    snapshot, model_dir = _checkpoint()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    helper_build = ["cmake", "--build", str(native_build), "--target", "minicpm3_tokenizer", "minicpm3_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    binary = Path(os.environ["TRTMC_BINARY"])
    assert (runtime / "libtrtmc_model_minicpm3.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    consumer = native_build / "minicpm3_e2e"
    assert consumer.is_file()
    prompts = [*case["prompts"], case["prompts"][0]]
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    checkpoint = {
        "model_dir": str(model_dir),
        "source": "local_override" if os.environ.get("TRTMC_MINICPM3_MODEL_DIR") else "hub_snapshot",
        "hf_id": MANIFEST["hf_id"],
        "requested_hf_revision": MANIFEST["hf_revision"],
        "cached_snapshot_revision": snapshot.name,
        "snapshot_content_trust": "local_hub_cache",
    }
    record_evidence("checkpoint", checkpoint)
    reference_work = tmp_path / "reference"
    with evidence_stage("reference"):
        expected = _run_reference(snapshot, model_dir, native_build, reference_work, case_name)
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its source"
    assert expected[case["eos_stop_prompt_index"]]["token_ids"][-1] == case["expected_eos_token_id"]
    record_evidence("reference", expected)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(reference_work / "checkpoint", bundle, MANIFEST["family"], MANIFEST["task"],
                           case.get("precision", MANIFEST["precision"]),
                           max_sequence_length=MANIFEST["max_sequence_length"],
                           tensor_parallel_size=MANIFEST["tensor_parallel_size"],
                           quantization=case.get("quantization")))
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"prompt": text, "max_new_tokens": case["max_new_tokens"]}
                                   for text in prompts]))
    with evidence_stage("native"):
        command = [str(consumer), str(bundle), str(runtime), str(requests)]
        result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=600)
        record_evidence("commands", {"argv": command})
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert len(actual) == len(expected)
        for native, reference in zip(actual, expected):
            assert reference["token_ids"] and reference["text"].strip()
            if exact:
                assert native == reference
            else:
                assert native["source_ids"] == reference["source_ids"]
                assert native["token_ids"] and native["text"].strip()
        assert actual[0] == actual[-1]
    if not exact:
        # Float16 and FP8 decoders may pick another greedy token: gate them on the logits of
        # the reference tokens instead.
        import numpy as np

        from families.minicpm3.tests.teacher_forced import compare, decoder_logits, read_section

        with evidence_stage("teacher_forced"):
            plan = read_section(bundle, "decoder.plan")
            references = np.load(reference_work / "reference_logits.npz")
            scores = []
            for index, reference in enumerate(expected):
                ids = reference["source_ids"] + reference["token_ids"][:-1]
                logits = decoder_logits(plan, ids)[len(reference["source_ids"]) - 1:]
                scores.append(compare(references[f"arr_{index}"], logits))
            kl = float(np.mean([score["kl_mean"] for score in scores]))
            top1 = float(np.mean([score["top1"] for score in scores]))
            record_evidence("teacher_forced", {"scores": scores, "kl_mean": kl, "top1": top1})
        assert kl <= case["teacher_forced_kl_mean"], {"teacher_forced_kl_mean": kl}
        assert top1 >= case["teacher_forced_top1_min"], {"teacher_forced_top1": top1}
    # Also exercise application dispatch through the ordinary native CLI.
    command = [str(binary), "run", str(bundle), "--runtime-root", str(runtime),
               "--prompt", prompts[0], "--max-new-tokens", str(case["max_new_tokens"])]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=180)
    record_evidence("commands", {"argv": command})
    target = expected[0] if exact else actual[0]
    assert json.loads(result.stdout.strip().splitlines()[-1])["token_ids"] == target["token_ids"]



if __name__ == "__main__":
    import transformers

    snapshot, model_dir, native_build, work = map(Path, sys.argv[1:5])
    case = next(item for item in MANIFEST["testcases"] if item["name"] == sys.argv[5])
    from families.minicpm3.tests.decoder_check import check_cached_decoder
    from families.minicpm3.tests.reference import stage_reference_checkpoint

    assert transformers.__version__ == "4.41.2"

    model_dir = stage_reference_checkpoint(snapshot, model_dir, work / "checkpoint")
    if resolve_family(load_model_metadata(model_dir))[0] != "minicpm3":
        raise ValueError("Pinned checkpoint is not MiniCPM3")
    check_cached_decoder(model_dir)
    _check_native_tokenizer(model_dir, native_build, work)
    prompts = [*case["prompts"], case["prompts"][0]]
    logits_path = None if case.get("exact_tokens", True) else work / "reference_logits.npz"
    expected = _reference(model_dir, prompts, case["max_new_tokens"], logits_path)
    (work / "reference.json").write_text(json.dumps(expected))
    (work / "environment.json").write_text(
        json.dumps({"python": sys.executable, "transformers": transformers.__version__})
    )
