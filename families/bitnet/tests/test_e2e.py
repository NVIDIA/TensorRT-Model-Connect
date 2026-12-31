# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned BitNet checkpoint -> TensorRT bundle -> native Task -> greedy tokens.

The unquantized bundle must reproduce the FP32 Transformers greedy tokens
exactly. The FP8 bundle (``bitnet-2b-4t-fp8.json``) must keep every native token
within ``near_tie_logit_tolerance`` of the FP32 top logit at its position, and
its decoder, forced through the native tokens, must stay within
``teacher_forced_kl_mean`` of FP32 Transformers (``thresholds/<case>.json``).
"""

import json
import os
from pathlib import Path
import subprocess
import sys

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/bitnet-2b-4t.json").read_text())
FP8_MANIFEST = json.loads((ROOT / "manifests/bitnet-2b-4t-fp8.json").read_text())


def pytest_generate_tests(metafunc):
    import pytest

    if "case_name" not in metafunc.fixturenames:
        return
    manifest = FP8_MANIFEST if metafunc.function.__name__ == "test_fp8_checkpoint_e2e" else MANIFEST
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
    for case in manifest["testcases"]:
        if model_filters and not model_filters.intersection({"bitnet", manifest["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select BitNet E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_BITNET_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  local_files_only=True))


def _reference(model_dir, prompts, max_new_tokens):
    import torch
    from transformers import AutoTokenizer, BitNetForCausalLM

    torch._dynamo.config.disable = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = BitNetForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float32, trust_remote_code=False, attn_implementation="eager",
    ).cuda().eval()
    results = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        prompt_length = inputs.input_ids.shape[1]
        with torch.inference_mode():
            # Native prefill uses the same one-token decoder as generation.
            # Bulk prefill changes FP32 reductions before BitNet's activation rounding.
            cache = None
            for position in range(prompt_length - 1):
                cache = model(input_ids=inputs.input_ids[:, position:position + 1],
                              attention_mask=inputs.attention_mask[:, :position + 1],
                              past_key_values=cache, use_cache=True, logits_to_keep=1).past_key_values
            output = model.generate(**inputs, past_key_values=cache,
                                    do_sample=False, num_beams=1, temperature=1.0, top_p=1.0, top_k=1,
                                    max_new_tokens=max_new_tokens,
                                    eos_token_id=model.generation_config.eos_token_id,
                                    pad_token_id=model.config.pad_token_id or model.config.eos_token_id)
        ids = output[0, prompt_length:].tolist()
        results.append({"source_ids": inputs.input_ids[0].tolist(), "token_ids": ids,
                        "text": tokenizer.decode(ids, skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)})
    return results


def _check_native_tokenizer(model_dir, native_build, tmp_path):
    from transformers import AutoTokenizer

    texts = ["The capital of France is", "ektedir", "NASA'S isn't an ordinary contraction.",
             "Café e\u0301 1234567890 中文かな 한국어", " A\tB\n\nC / 42! 😀",
             "<|begin_of_text|>Hello<|end_of_text|>", ""]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    path = tmp_path / "tokenizer-texts.json"
    path.write_text(json.dumps(texts, ensure_ascii=False))
    command = [str(native_build / "bitnet_tokenizer"), str(model_dir / "tokenizer.json"), str(path)]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=60)
    assert json.loads(result.stdout) == [tokenizer.encode(text) for text in texts]


def _run_reference(model_dir, native_build, work, case_name):
    from tools.ci.environment import prepared_python
    from tools.e2e_evidence import record_evidence

    repository = Path(__file__).resolve().parents[3]
    python = prepared_python(repository, "bitnet", dict(os.environ))
    work.mkdir()
    environment = os.environ.copy()
    environment.pop("PYTHONHOME", None)
    environment["PYTHONPATH"] = os.pathsep.join(
        str(path) for path in (repository / "core/builder", repository)
    )
    command = [str(python), "-m", "families.bitnet.tests.test_e2e",
               str(model_dir.resolve()), str(native_build.resolve()), str(work), case_name]
    record_evidence("commands", {"argv": command})
    subprocess.run(command, check=True, env=environment, cwd=repository, timeout=1800)
    record_evidence("reference_environment", json.loads((work / "environment.json").read_text()))
    return json.loads((work / "reference.json").read_text())


def test_official_checkpoint_e2e(case_name, tmp_path):
    from tools.e2e_evidence import evidence_stage, record_evidence

    case = next(item for item in MANIFEST["testcases"] if item["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "bitnet"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    helper_build = ["cmake", "--build", str(native_build), "--target", "bitnet_tokenizer", "bitnet_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    binary = Path(os.environ["TRTMC_BINARY"])
    assert (runtime / "libtrtmc_model_bitnet.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    consumer = native_build / "bitnet_e2e"
    assert consumer.is_file()
    prompts = [*case["prompts"], case["prompts"][0]]
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    checkpoint = {"model_dir": str(model_dir), "source": "local_override"}
    if not os.environ.get("TRTMC_BITNET_MODEL_DIR"):
        checkpoint.update(
            source="hub_snapshot", hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]
        )
    record_evidence("checkpoint", checkpoint)
    with evidence_stage("reference"):
        expected = _run_reference(model_dir, native_build, tmp_path / "reference", case_name)
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its source"
    assert expected[2]["token_ids"][-1] == 128009, "chat case must exercise the second EOS label"
    record_evidence("reference", expected)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, MANIFEST["family"], MANIFEST["task"],
                           MANIFEST["precision"], max_sequence_length=MANIFEST["max_sequence_length"],
                           tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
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
            assert native == reference
        assert actual[0] == actual[-1]
    # Also exercise application dispatch through the ordinary native CLI.
    command = [str(binary), "run", str(bundle), "--runtime-root", str(runtime),
               "--prompt", prompts[0], "--max-new-tokens", str(case["max_new_tokens"])]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=180)
    record_evidence("commands", {"argv": command})
    assert json.loads(result.stdout.strip().splitlines()[-1])["token_ids"] == expected[0]["token_ids"]


def test_fp8_checkpoint_e2e(case_name, tmp_path):
    import torch
    from tools.ci.environment import prepared_python
    from tools.e2e_evidence import evidence_stage, record_evidence
    from families.bitnet.tests.fp8_check import engine_log_probs

    case = next(item for item in FP8_MANIFEST["testcases"] if item["name"] == case_name)
    thresholds = json.loads((ROOT / "thresholds" / f"{case_name}.json").read_text())["threshold_overrides"]
    model_dir = _checkpoint()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    subprocess.run(["cmake", "--build", str(native_build), "--target", "bitnet_e2e"], check=True, timeout=1800)
    record_evidence("inputs", {"manifest": FP8_MANIFEST, "case": case})
    bundle = tmp_path / FP8_MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, FP8_MANIFEST["family"], FP8_MANIFEST["task"],
                           FP8_MANIFEST["precision"], max_sequence_length=FP8_MANIFEST["max_sequence_length"],
                           tensor_parallel_size=FP8_MANIFEST["tensor_parallel_size"],
                           quantization=FP8_MANIFEST["quantization"]))
    prompts = [*case["prompts"], case["prompts"][0]]
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"prompt": text, "max_new_tokens": case["max_new_tokens"]} for text in prompts]))
    with evidence_stage("native"):
        result = subprocess.run([str(native_build / "bitnet_e2e"), str(bundle), str(runtime), str(requests)],
                                check=True, text=True, capture_output=True, timeout=600)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    assert actual[0] == actual[-1]
    sequences = [(item["source_ids"], item["token_ids"]) for item in actual[:-1]]
    work = tmp_path / "reference"
    work.mkdir()
    (work / "sequences.json").write_text(json.dumps(sequences))
    repository = Path(__file__).resolve().parents[3]
    environment = os.environ.copy()
    environment.pop("PYTHONHOME", None)
    environment["PYTHONPATH"] = os.pathsep.join(str(path) for path in (repository / "core/builder", repository))
    with evidence_stage("reference"):
        python = prepared_python(repository, "bitnet", dict(os.environ))
        subprocess.run([str(python), "-m", "families.bitnet.tests.fp8_check", str(model_dir.resolve()), str(work)],
                       check=True, env=environment, cwd=repository, timeout=1800)
        reference = torch.load(work / "forced_reference.pt")
        record_evidence(
            "reference",
            {
                "mode": "hf_transformers_fp32_teacher_forced",
                "forced_reference": work / "forced_reference.pt",
                "native_token_logit_gaps": [expected["gaps"] for expected in reference],
            },
        )
    with evidence_stage("compare"):
        gaps, divergences = [], []
        for (source, generated), expected in zip(sequences, reference, strict=True):
            assert generated and len(source) + len(generated) <= FP8_MANIFEST["max_sequence_length"]
            log_probs = engine_log_probs(bundle, [*source, *generated])
            assert torch.isfinite(log_probs).all()
            truth = expected["log_probs"]
            divergences.append((truth.exp() * (truth - log_probs)).sum(-1))
            gaps.extend(expected["gaps"])
        kl = float(torch.cat(divergences).mean())
        record_evidence("teacher_forced", {"kl_mean": kl, "largest_gap": max(gaps),
                                           "thresholds": thresholds})
        assert max(gaps) <= thresholds["near_tie_logit_tolerance"], {"gaps": gaps}
        assert kl <= thresholds["teacher_forced_kl_mean"], {"teacher_forced_kl_mean": kl}



if __name__ == "__main__":
    import transformers

    model_dir, native_build, work = map(Path, sys.argv[1:4])
    case = next(item for item in MANIFEST["testcases"] if item["name"] == sys.argv[4])
    from families.bitnet.tests.decoder_check import check_cached_decoder

    from importlib.metadata import distribution

    direct_url = json.loads(distribution("transformers").read_text("direct_url.json") or "{}")
    assert direct_url.get("url") == (
        "https://codeload.github.com/huggingface/transformers/tar.gz/096f25ae1f501a084d8ff2dcaf25fbc2bd60eba4"
    )

    check_cached_decoder()
    _check_native_tokenizer(model_dir, native_build, work)
    prompts = [*case["prompts"], case["prompts"][0]]
    expected = _reference(model_dir, prompts, case["max_new_tokens"])
    (work / "reference.json").write_text(json.dumps(expected))
    (work / "environment.json").write_text(
        json.dumps({"python": sys.executable, "transformers": transformers.__version__})
    )
